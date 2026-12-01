// SPDX-License-Identifier: GPL-2.0

//! Virtual Function I/O (VFIO) devices and callback data.
//!
//! `DeviceBase` combines a C VFIO device structure with the data its callbacks use.
//! [`Device`] and the bus-specific devices are aliases of it, such as
#![cfg_attr(
    CONFIG_VFIO_PCI_CORE = "y",
    doc = "[`vfio::pci::Device`](kernel::vfio::pci::Device)."
)]
#![cfg_attr(not(CONFIG_VFIO_PCI_CORE = "y"), doc = "`vfio::pci::Device`.")]
//!
//! C header: [`include/linux/vfio.h`](srctree/include/linux/vfio.h)

use crate::{
    bindings,
    prelude::*,
    sync::aref::AlwaysRefCounted,
    types::{
        ForeignOwnable,
        NotThreadSafe,
        Opaque, //
    },
    uaccess::{
        UserPtr,
        UserSlice, //
    }, //
};
use core::{
    cell::UnsafeCell,
    marker::PhantomData,
    ops::Range,
    ptr::NonNull, //
};

#[cfg(CONFIG_VFIO_PCI_CORE = "y")]
pub mod pci;

/// Reset the VFIO device.
pub const DEVICE_RESET: u32 = bindings::VFIO_DEVICE_RESET;

/// The context in which a VFIO device reference is valid.
///
/// Callback views can only be borrowed from the corresponding VFIO trampoline.
/// They cannot be refcounted or shared across threads.
pub trait DeviceContext: private::Sealed {}

/// A callback context in which VFIO keeps the device open.
///
/// Registration data and open data are available throughout such a callback.
pub trait IoContext: DeviceContext {}

/// An ordinary device reference, without callback-specific operations.
pub struct Normal;

/// The device is undergoing its exclusive first-open callback.
pub struct Open;

/// The device is borrowed for a VFIO ioctl callback on the current thread.
pub struct Ioctl;

/// The device is borrowed for a VFIO read callback on the current thread.
pub struct Read;

/// The device is borrowed for a VFIO write callback on the current thread.
pub struct Write;

/// The device is borrowed for a VFIO mmap callback on the current thread.
pub struct Mmap;

/// The device is borrowed for a VFIO region-info callback on the current thread.
pub struct GetRegionInfo;

/// The device is borrowed for a function reset requested by its user, on the current thread.
pub struct Reset;

mod private {
    pub trait Sealed {}

    impl Sealed for super::Normal {}
    impl Sealed for super::Open {}
    impl Sealed for super::Write {}
    impl Sealed for super::Mmap {}
    impl Sealed for super::Ioctl {}
    impl Sealed for super::Read {}
    impl Sealed for super::GetRegionInfo {}
    impl Sealed for super::Reset {}
}

impl DeviceContext for Normal {}
impl DeviceContext for Open {}
impl DeviceContext for Write {}
impl DeviceContext for Mmap {}
impl DeviceContext for Ioctl {}
impl DeviceContext for Read {}
impl DeviceContext for GetRegionInfo {}
impl DeviceContext for Reset {}

impl IoContext for Write {}
impl IoContext for Mmap {}
impl IoContext for Ioctl {}
impl IoContext for Read {}
impl IoContext for GetRegionInfo {}
impl IoContext for Reset {}

/// The data the driver of a [`Device`] shares with its callbacks.
///
/// Bus-specific operations traits, such as `vfio::pci::Operations`, extend this trait.
pub trait Operations: Sized + Send + Sync + 'static {
    /// Data owned by the registration and passed to VFIO callbacks.
    ///
    /// It can borrow resources of the driver's binding for `'reg`. Per-device state lives here.
    type RegistrationData<'reg>: Send + Sync + 'reg;

    /// Data shared by callbacks from the first successful open until the last close.
    ///
    /// It can borrow the registration data, of lifetime `'reg`, for `'open`.
    type OpenData<'open, 'reg: 'open>: Send + Sync + 'open;
}

/// Callback data stored after the C device structure.
///
/// The registration data and the open data of `T` are both written with the placeholder
/// lifetime `'static`, because the device has no lifetime to name.
///
/// # Invariants
///
/// `reg_data` is `None` until a registration publishes its data, and is not changed again. The
/// data is pinned and remains valid while the device is registered. After unregistration or a
/// failed registration attempt, the pointer may dangle; its pointee must never again be
/// accessed through this device.
/// `open_data` is `None` outside a successful first open, otherwise it owns a pinned allocation
/// until the last close. The bus-specific layer drains callbacks before either is released.
struct CallbackData<T: Operations> {
    reg_data: UnsafeCell<Option<NonNull<T::RegistrationData<'static>>>>,
    open_data: UnsafeCell<Option<NonNull<T::OpenData<'static, 'static>>>>,
}

/// A C VFIO device structure `Raw`, followed by the callback data of the driver `T`.
///
/// `raw` is the first field, so the `vfio_device` at the beginning of `Raw` is also at the
/// beginning of `Self`, as `vfio_alloc_device()` requires.
///
/// Use the aliases [`Device`] and `vfio::pci::Device`.
///
/// # Invariants
///
/// - `Raw` is a C structure that begins with its `struct vfio_device`.
/// - The data stored is only valid as described for `CallbackData`.
/// - `raw` is initialized and remains alive while borrowed. The reference count of its embedded
///   `vfio_device` owns the allocation.
/// - For [`Open`] and [`IoContext`] references, registration data is published and remains
///   valid for the reference's lifetime.
#[doc(hidden)]
#[repr(C)]
pub struct DeviceBase<Raw, T: Operations, Ctx: DeviceContext = Normal> {
    raw: Opaque<Raw>,
    data: CallbackData<T>,
    _context: PhantomData<(T, Ctx, NotThreadSafe)>,
}

/// A VFIO device, wrapping `struct vfio_device`.
pub type Device<T, Ctx = Normal> = DeviceBase<bindings::vfio_device, T, Ctx>;

#[cfg_attr(not(CONFIG_VFIO_PCI_CORE = "y"), expect(dead_code))]
impl<Raw, T: Operations, Ctx: DeviceContext> DeviceBase<Raw, T, Ctx> {
    /// Initializes the Rust fields of a newly allocated device.
    ///
    /// # Safety
    ///
    /// `this` must point to an allocation with the size and alignment of `Self`, whose `raw`
    /// has been initialized. `Raw` must be a C structure that begins with its
    /// `struct vfio_device`. Nothing else may access the allocation during this call.
    unsafe fn init(this: *mut Self) {
        // SAFETY: The caller provides exclusive access to a suitable allocation.
        // INVARIANT: No data is published, and no open data exists.
        unsafe {
            (&raw mut (*this).data).write(CallbackData {
                reg_data: UnsafeCell::new(None),
                open_data: UnsafeCell::new(None),
            })
        };
        // SAFETY: By the same reasoning above, `_context` can be written.
        unsafe { (&raw mut (*this)._context).write(PhantomData) };
    }

    /// Recovers `&Self` from the `vfio_device` VFIO passes to a callback.
    ///
    /// # Safety
    ///
    /// `vdev` must point to the `vfio_device` at the beginning of a `Self` that remains alive
    /// for `'a`. The caller must provide the guarantees of `Ctx` throughout the borrow.
    unsafe fn from_raw_vfio<'a>(vdev: *mut bindings::vfio_device) -> &'a Self {
        // SAFETY: By the type invariants, `Raw` begins with its `vfio_device`, and `raw` is the
        // first field of `Self`. The caller guarantees validity.
        // INVARIANT: The caller provides the guarantees of `Ctx`.
        unsafe { &*vdev.cast() }
    }

    fn as_raw(&self) -> *mut Raw {
        self.raw.get()
    }

    fn as_raw_vfio(&self) -> *mut bindings::vfio_device {
        // By the type invariants, `Raw` begins with its `vfio_device`.
        self.as_raw().cast()
    }
}

#[cfg_attr(not(CONFIG_VFIO_PCI_CORE = "y"), expect(dead_code))]
impl<Raw, T: Operations> DeviceBase<Raw, T> {
    /// Publishes the registration data passed to callbacks.
    ///
    /// Returns [`EBUSY`] if registration data has been published before, so that a device can
    /// be registered at most once.
    ///
    /// # Safety
    ///
    /// The caller must serialize calls for this device. `data` must point to pinned data that
    /// remains valid until the device has been unregistered or, if registration fails, is not
    /// accessed through this device.
    unsafe fn publish_registration_data<'reg>(
        &self,
        data: NonNull<T::RegistrationData<'reg>>,
    ) -> Result {
        // SAFETY: The caller serializes publication, and callbacks only read the slot.
        if unsafe { (*self.data.reg_data.get()).is_some() } {
            return Err(EBUSY);
        }
        // SAFETY: The slot is unpublished, so the device has not been registered and no
        // callback can read the slot.
        // INVARIANT: The slot is written once; the caller keeps `data` valid.
        unsafe { *self.data.reg_data.get() = Some(data.cast()) };
        Ok(())
    }

    /// Destroys the open data.
    ///
    /// # Safety
    ///
    /// Call once after a successful [`DeviceBase::open`], with all I/O callbacks drained and
    /// the next first open excluded. Registration data and the resources the open data borrows
    /// must remain alive.
    unsafe fn close(&self) {
        // SAFETY: The last close exclusively takes the allocation published by `open()`.
        let raw = unsafe { &mut *self.data.open_data.get() }
            .take()
            .expect("VFIO OpenData is expected to be populated.");
        // SAFETY: `raw` came from `into_foreign()` in `open()` and is not used again. The
        // allocation is destroyed without moving it.
        drop(unsafe {
            <Pin<KBox<T::OpenData<'static, 'static>>>>::from_foreign(raw.as_ptr().cast())
        });
    }
}

#[cfg_attr(not(CONFIG_VFIO_PCI_CORE = "y"), expect(dead_code))]
impl<Raw, T: Operations> DeviceBase<Raw, T, Open> {
    /// Creates the open data from the registration data.
    ///
    /// The [`Open`] context guarantees an exclusive first open of a registered device, whose
    /// registration data remains valid until the last close.
    ///
    /// # Safety
    ///
    /// - No open data may exist.
    /// - The caller chooses `'a` and `'reg`; this function cannot tie either to the time the
    ///   data is valid. `init` must therefore use the registration data parametrically, as a
    ///   function generic over its lifetimes does: nothing borrowed from it may escape, other
    ///   than into the returned open data.
    /// - `init` must not capture references that are only valid for the callback and store
    ///   them in the open data, which outlives the callback.
    /// - The open data must be destroyed with [`DeviceBase::close`] at the last close.
    unsafe fn open<'a, 'reg: 'a, I>(
        &'a self,
        init: impl FnOnce(&'a T::RegistrationData<'reg>) -> I,
    ) -> Result
    where
        I: PinInit<T::OpenData<'a, 'reg>, Error>,
    {
        // SAFETY: By the type invariants, an `Open` reference only exists for a registered
        // device, which has published registration data that nothing changes anymore. The
        // data remains valid until the last close.
        let reg_data = unsafe { *self.data.reg_data.get() }
            .expect("VFIO registration data is expected to be published.");
        // SAFETY: By the same reasoning above, the registration data is valid; only its
        // lifetime is named here.
        let reg_data = unsafe { reg_data.cast::<T::RegistrationData<'reg>>().as_ref() };

        // Allocate before calling the driver so allocation failure cannot follow open.
        let data = KBox::pin_init(pin_init::pin_init_scope(|| Ok(init(reg_data))), GFP_KERNEL)?;
        // The stored type only differs in lifetimes, which do not affect the layout.
        let raw = data.into_foreign().cast::<T::OpenData<'static, 'static>>();
        // SAFETY: The first open is exclusive, and no I/O callback runs before it returns.
        // INVARIANT: The allocation is pinned and owned by the slot until `close()`.
        unsafe { *self.data.open_data.get() = NonNull::new(raw) };
        Ok(())
    }
}

#[cfg_attr(not(CONFIG_VFIO_PCI_CORE = "y"), expect(dead_code))]
impl<Raw, T: Operations, Ctx: IoContext> DeviceBase<Raw, T, Ctx> {
    /// Returns the registration data and the open data, for an I/O callback.
    ///
    /// # Safety
    ///
    /// The data is named with the placeholder lifetime `'static`, which is not the time the
    /// data is valid. The caller must use both parametrically, as a function generic over
    /// their lifetimes does: nothing borrowed from them may outlive the callback, and nothing
    /// borrowed for the callback may be stored in them.
    unsafe fn callback_data(
        &self,
    ) -> (
        &T::RegistrationData<'static>,
        Pin<&T::OpenData<'static, 'static>>,
    ) {
        // SAFETY: By the type invariants, an `IoContext` reference only exists during an I/O
        // callback on an open, registered device. VFIO excludes the last close and
        // unregistration for its duration, so by the type invariants of `CallbackData` both
        // slots hold valid data that nothing changes, and the open data is pinned.
        let reg_data = unsafe { *self.data.reg_data.get() }
            .expect("VFIO registration data is expected to be published.");
        // SAFETY: By the same reasoning above, nothing changes the open data slot.
        let open_data = unsafe { *self.data.open_data.get() }
            .expect("VFIO OpenData is expected to be populated.");
        // SAFETY: By the same reasoning above, the registration data is valid for this callback.
        let reg_data = unsafe { reg_data.as_ref() };
        // SAFETY: By the same reasoning above, the open data is valid for this callback.
        let open_data = unsafe { open_data.as_ref() };
        // SAFETY: By the same reasoning above, the open data is pinned until the last close.
        (reg_data, unsafe { Pin::new_unchecked(open_data) })
    }
}

// SAFETY: VFIO uses the embedded class device's refcount to own the full allocation.
unsafe impl<Raw, T: Operations> AlwaysRefCounted for DeviceBase<Raw, T> {
    fn inc_ref(&self) {
        // SAFETY: A shared reference keeps the initialized VFIO device alive.
        unsafe { bindings::get_device(&raw mut (*self.as_raw_vfio()).device) };
    }

    unsafe fn dec_ref(obj: NonNull<Self>) {
        // By the type invariants, `Raw` begins with its `vfio_device`, and `raw` is the first
        // field of `Self`.
        let vdev = obj.as_ptr().cast::<bindings::vfio_device>();
        // SAFETY: The caller owns the VFIO reference being released.
        unsafe { bindings::put_device(&raw mut (*vdev).device) };
    }
}

// SAFETY: VFIO serializes open/close transitions, and callback data is `Send + Sync`.
unsafe impl<Raw, T: Operations> Send for DeviceBase<Raw, T> {}

// SAFETY: Shared access only changes the embedded class device's reference count. I/O callbacks
// share `Sync` data; VFIO excludes them from mutations of `open_data` during first open and
// last close, and registration data follows the registration lifetime. Mutable C state is
// managed by the VFIO core.
unsafe impl<Raw, T: Operations> Sync for DeviceBase<Raw, T> {}

/// Capability buffer supplied by VFIO for a region-info callback.
pub struct InfoCap<'a> {
    #[cfg_attr(not(CONFIG_VFIO_PCI_CORE = "y"), expect(dead_code))]
    raw: &'a mut bindings::vfio_info_cap,
}

/// Opaque wrapper around a `char __user *` buffer from a VFIO read or write callback.
///
/// Provides bounds-checked copying of kernel data into the user-space buffer.
///
/// This type cannot be constructed by driver code — it is only created by the
/// callback trampoline.
pub struct UserBuf {
    ptr: UserPtr,
    count: usize,
}

impl UserBuf {
    /// Returns the buffer length in bytes.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Limit this callback's transfer to at most `count` bytes.
    pub fn truncate(&mut self, count: usize) {
        self.count = self.count.min(count);
    }

    /// Overwrite the part of `data` that overlaps a completed region read.
    ///
    /// `read_offset` is the starting region offset and `read_len` is the number of
    /// bytes returned by the read. `data_offset` locates `data` within the same region.
    pub fn write_overlapping(
        &self,
        read_offset: u64,
        read_len: usize,
        data_offset: u64,
        data: &[u8],
    ) -> Result {
        if read_len > self.len() {
            return Err(EINVAL);
        }
        let read_end = read_offset.checked_add(read_len as u64).ok_or(EOVERFLOW)?;
        let data_end = data_offset
            .checked_add(data.len() as u64)
            .ok_or(EOVERFLOW)?;
        let start = read_offset.max(data_offset);
        let end = read_end.min(data_end);
        if start >= end {
            return Ok(());
        }

        // These differences are bounded by `read_len` and `data.len()`.
        let buf_offset = (start - read_offset) as usize;
        let data_start = (start - data_offset) as usize;
        let data_end = (end - data_offset) as usize;
        self.write_at(buf_offset, &data[data_start..data_end])
    }

    /// Copy the part of a pending region write that overlaps `data` into `data`.
    ///
    /// `write_offset` is the starting region offset of the write. `data_offset` locates
    /// `data` within the same region. Returns the range of `data` that was filled.
    pub fn read_overlapping(
        &self,
        write_offset: u64,
        data_offset: u64,
        data: &mut [u8],
    ) -> Result<Range<usize>> {
        let write_end = write_offset
            .checked_add(self.len() as u64)
            .ok_or(EOVERFLOW)?;
        let data_end = data_offset
            .checked_add(data.len() as u64)
            .ok_or(EOVERFLOW)?;
        let start = write_offset.max(data_offset);
        let end = write_end.min(data_end);
        if start >= end {
            return Ok(0..0);
        }

        // These differences are bounded by `self.len()` and `data.len()`.
        let src = self.ptr.wrapping_byte_add((start - write_offset) as usize);
        let range = (start - data_offset) as usize..(end - data_offset) as usize;
        UserSlice::new(src, range.len())
            .reader()
            .read_slice(&mut data[range.clone()])?;
        Ok(range)
    }

    /// Copy `data` to the user buffer at byte offset `offset`.
    ///
    /// Returns [`EFAULT`] if the copy fails, [`EINVAL`] if the write would
    /// exceed the buffer bounds.
    fn write_at(&self, offset: usize, data: &[u8]) -> Result {
        let end = offset.checked_add(data.len()).ok_or(EOVERFLOW)?;
        if end > self.count {
            return Err(EINVAL);
        }
        let dest = self.ptr.wrapping_byte_add(offset);
        let mut writer = UserSlice::new(dest, data.len()).writer();
        writer.write_slice(data)
    }
}
