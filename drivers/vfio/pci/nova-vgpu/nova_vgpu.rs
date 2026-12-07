// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

//! NVIDIA vGPU VFIO variant driver.
//!
//! Nova VFs own an instance between the first VFIO open and last close. Other
//! matching devices use ordinary PCI passthrough.

use core::ops::Range;
use kernel::{
    bindings,
    device::{
        Bound,
        Core, //
    },
    io::resource::Flags,
    pci,
    prelude::*,
    sync::{
        CondVar,
        Mutex,
        MutexGuard, //
    },
    uaccess::{
        UserSlice,
        UserSliceReader,
        UserSliceWriter, //
    },
    vfio::{
        self,
        pci::{
            GetRegionInfo,
            Ioctl,
            Mapping,
            Mmap,
            Open,
            Position,
            Read,
            RegionInfo,
            Write, //
        }, //
    }, //
};
use nova_core::{
    NovaCoreVfApi,
    NovaCoreVfApiHandle,
    VgpuInstance, //
};

struct NovaVgpuOps;

struct VgpuRegistration<'a> {
    api: NovaCoreVfApiHandle<'a>,
    gfid: u32,
}

#[derive(Default)]
struct InstanceState {
    active: bool,
    resetting: bool,
    reset_error: Option<Error>,
    fb_bar_reg: u64,
}

#[pin_data]
struct NovaVgpuRegData<'a> {
    pdev: &'a pci::Device<Bound>,
    vgpu: Option<VgpuRegistration<'a>>,
    fb_bar: Option<u32>,
    #[pin]
    state: Mutex<InstanceState>,
    #[pin]
    reset_done: CondVar,
}

impl NovaVgpuRegData<'_> {
    fn lock_instance(&self) -> MutexGuard<'_, InstanceState> {
        let mut state = self.state.lock();
        while state.resetting {
            self.reset_done.wait(&mut state);
        }
        state
    }
}

struct NovaVgpuOpenData<'a, 'res> {
    registration: &'a NovaVgpuRegData<'res>,
    instance: Option<VgpuInstance<'res>>,
}

impl<'a, 'res> NovaVgpuOpenData<'a, 'res> {
    fn new(
        dev: &vfio::pci::Device<NovaVgpuOps, Open>,
        rd: &'a NovaVgpuRegData<'res>,
    ) -> Result<Self> {
        let mut state = rd.lock_instance();
        let instance = match &rd.vgpu {
            Some(vgpu) => {
                // The firmware DBDF format has a 16-bit PCI segment field.
                let segment = u16::try_from(rd.pdev.domain_nr()).map_err(|_| EOVERFLOW)?;
                let dbdf = (u32::from(segment) << 16) | u32::from(rd.pdev.dev_id().into_raw());
                let vm_pid = kernel::current!().tgid().try_into()?;
                let instance = vgpu.api.open(vgpu.gfid, dbdf, vm_pid)?;
                let info = instance.type_info();
                // The vGPU type defines the PCI device ID and subsystem ID that the guest
                // sees, and the firmware reports them for the instance. They do not have
                // to match the IDs of the host VF. The device ID is set here; the
                // subsystem ID is replaced on every config space read, see read().
                dev.set_device_id(info.pci_dev_id as u16);
                state.active = true;
                state.reset_error = None;
                state.fb_bar_reg = 0;
                Some(instance)
            }
            None => None,
        };
        Ok(Self {
            registration: rd,
            instance,
        })
    }

    fn bar1_size(&self) -> Result<Option<u64>> {
        let (Some(instance), Some(fb_bar)) = (&self.instance, self.registration.fb_bar) else {
            return Ok(None);
        };
        let physical = self.registration.pdev.resource_len(fb_bar)?;
        let size = instance
            .type_info()
            .bar1_length
            .checked_mul(1 << 20)
            .ok_or(EOVERFLOW)?;
        if size != 0 && !size.is_power_of_two() {
            return Err(EINVAL);
        }
        Ok(Some(size.min(physical)))
    }

    /// Returns the length to which a `len`-byte access at `position` has to be shortened to
    /// stay within the vGPU's BAR1, or `None` if the access needs no limit.
    fn bar1_limit(&self, len: usize, position: &Position<'_>) -> Result<Option<usize>> {
        if len == 0 || Some(position.region_index()) != self.registration.fb_bar {
            return Ok(None);
        }
        if let Some(size) = self.bar1_size()? {
            let offset = position.region_offset();
            if offset >= size {
                return Err(EINVAL);
            }
            if size - offset < len as u64 {
                return Ok(Some((size - offset) as usize));
            }
        }
        Ok(None)
    }
}

/// Overrides fields of a completed region read in the user buffer.
///
/// The fields must not overlap and have to be passed in ascending offset order, as the buffer
/// is only walked forward.
struct ReadOverride {
    writer: UserSliceWriter,
    /// Region offset of the writer's current position.
    offset: u64,
}

impl ReadOverride {
    /// `writer` starts at region offset `offset`, where a read returned `count` bytes.
    fn new(mut writer: UserSliceWriter, offset: u64, count: usize) -> Self {
        writer.truncate(count);
        Self { writer, offset }
    }

    /// Replaces the bytes of the read that overlap `data`, located at `data_offset` in the
    /// region.
    fn apply(&mut self, data_offset: u64, data: &[u8]) -> Result {
        let read_end = self
            .offset
            .checked_add(self.writer.len() as u64)
            .ok_or(EOVERFLOW)?;
        let data_end = data_offset
            .checked_add(data.len() as u64)
            .ok_or(EOVERFLOW)?;
        let start = self.offset.max(data_offset);
        let end = read_end.min(data_end);
        if start >= end {
            return Ok(());
        }

        // These differences are bounded by the writer's length and `data.len()`.
        self.writer.skip((start - self.offset) as usize)?;
        self.writer
            .write_slice(&data[(start - data_offset) as usize..(end - data_offset) as usize])?;
        self.offset = end;
        Ok(())
    }
}

/// Copies the bytes of a pending region write that overlap `data` into `data`.
///
/// `reader` holds the data of a write at region offset `write_offset`; it is not advanced.
/// `data_offset` locates `data` within the same region. Returns the range of `data` that was
/// filled.
fn peek_write(
    reader: &UserSliceReader,
    write_offset: u64,
    data_offset: u64,
    data: &mut [u8],
) -> Result<Range<usize>> {
    let write_end = write_offset
        .checked_add(reader.len() as u64)
        .ok_or(EOVERFLOW)?;
    let data_end = data_offset
        .checked_add(data.len() as u64)
        .ok_or(EOVERFLOW)?;
    let start = write_offset.max(data_offset);
    let end = write_end.min(data_end);
    if start >= end {
        return Ok(0..0);
    }

    // These differences are bounded by `reader.len()` and `data.len()`.
    let range = (start - data_offset) as usize..(end - data_offset) as usize;
    // The VFIO core fetches the write from user space again, so the copy made here may differ
    // from what it stores. Use it for the driver's own bookkeeping only.
    let mut peek = reader.clone_reader();
    peek.skip((start - write_offset) as usize)?;
    peek.read_slice(&mut data[range.clone()])?;
    Ok(range)
}

impl Drop for NovaVgpuOpenData<'_, '_> {
    fn drop(&mut self) {
        let mut state = self.registration.lock_instance();
        state.active = false;
        drop(self.instance.take());
    }
}

impl vfio::Operations for NovaVgpuOps {
    type RegistrationData<'res> = NovaVgpuRegData<'res>;
    type OpenData<'reg, 'res: 'reg> = NovaVgpuOpenData<'reg, 'res>;
}

#[vtable]
impl vfio::pci::Operations for NovaVgpuOps {
    const NAME: &'static CStr = c"nova-vgpu-vfio-pci";

    fn open_device<'a, 'res: 'a>(
        dev: &vfio::pci::Device<Self, Open>,
        rd: &'a NovaVgpuRegData<'res>,
    ) -> impl PinInit<Self::OpenData<'a, 'res>, Error> + 'a {
        NovaVgpuOpenData::new(dev, rd)
    }

    fn ioctl<'res>(
        dev: &vfio::pci::Device<Self, Ioctl>,
        rd: &NovaVgpuRegData<'res>,
        open_data: Pin<&Self::OpenData<'_, 'res>>,
        cmd: u32,
        arg: usize,
    ) -> Result<isize> {
        // The core checks ioeventfd bounds against the physical BAR and writes
        // without calling write(), bypassing the vGPU's bar1_limit() check.
        // Checking a copy here could race with the core's later copy from userspace.
        // On rejection, QEMU falls back to its userspace eventfd handler, whose
        // writes pass through write() and bar1_limit().
        if cmd == vfio::DEVICE_IOEVENTFD && open_data.instance.is_some() {
            return Err(ENOTTY);
        }
        let result = dev.core_ioctl(cmd, arg)?;
        if cmd == vfio::DEVICE_RESET {
            if let Some(error) = rd.state.lock().reset_error {
                return Err(error);
            }
        }
        Ok(result)
    }

    fn read<'res>(
        dev: &vfio::pci::Device<Self, Read>,
        rd: &NovaVgpuRegData<'res>,
        open_data: Pin<&Self::OpenData<'_, 'res>>,
        buf: UserSlice,
        position: &mut Position<'_>,
    ) -> Result<isize> {
        let mut writer = buf.writer();
        if let Some(instance) = &open_data.instance {
            if position.region_index() == vfio::pci::CONFIG_REGION_INDEX {
                let offset = position.region_offset();
                return position.with_temporary(|next| {
                    let count = dev.core_read(&writer, next)?;
                    // The fields overridden below do not overlap and are in ascending config
                    // space offset order.
                    let mut overrides = ReadOverride::new(writer, offset, count.try_into()?);
                    if let (Some(size), Some(fb_bar)) = (open_data.bar1_size()?, rd.fb_bar) {
                        let reg = rd.state.lock().fb_bar_reg & !size.wrapping_sub(1);
                        // Byte 0 holds only the flag bits, which the core has filled in.
                        overrides.apply(
                            u64::from(bindings::PCI_BASE_ADDRESS_0) + 4 * u64::from(fb_bar) + 1,
                            &reg.to_le_bytes()[1..],
                        )?;
                    }
                    // A VF has no device ID of its own, so the core keeps it in vconfig, where
                    // it is set once at open. The core reads the subsystem ID from the hardware,
                    // as a firmware update can change it there, so replace it on every read.
                    overrides.apply(
                        u64::from(bindings::PCI_SUBSYSTEM_ID),
                        &(instance.type_info().pci_subsys_id as u16).to_le_bytes(),
                    )?;
                    Ok(count)
                });
            }
        }
        if let Some(limit) = open_data.bar1_limit(writer.len(), position)? {
            writer.truncate(limit);
        }
        dev.core_read(&writer, position)
    }

    fn write<'res>(
        dev: &vfio::pci::Device<Self, Write>,
        rd: &NovaVgpuRegData<'res>,
        open_data: Pin<&Self::OpenData<'_, 'res>>,
        buf: UserSlice,
        position: &mut Position<'_>,
    ) -> Result<isize> {
        let mut reader = buf.reader();
        if let Some(fb_bar) = rd.fb_bar {
            if position.region_index() == vfio::pci::CONFIG_REGION_INDEX {
                let mut written = [0; 8];
                let range = peek_write(
                    &reader,
                    position.region_offset(),
                    u64::from(bindings::PCI_BASE_ADDRESS_0) + 4 * u64::from(fb_bar),
                    &mut written,
                )?;
                if !range.is_empty() {
                    let mut state = rd.state.lock();
                    let mut reg = state.fb_bar_reg.to_le_bytes();
                    reg[range.clone()].copy_from_slice(&written[range]);
                    state.fb_bar_reg = u64::from_le_bytes(reg);
                }
            }
        }
        if let Some(limit) = open_data.bar1_limit(reader.len(), position)? {
            reader.truncate(limit);
        }
        dev.core_write(&reader, position)
    }

    fn mmap<'res>(
        dev: &vfio::pci::Device<Self, Mmap>,
        rd: &NovaVgpuRegData<'res>,
        open_data: Pin<&Self::OpenData<'_, 'res>>,
        mapping: &mut Mapping<'_>,
    ) -> Result {
        if Some(mapping.region_index()) == rd.fb_bar {
            if let Some(size) = open_data.bar1_size()? {
                if mapping.region_end()? > size {
                    return Err(EINVAL);
                }
            }
        }
        dev.core_mmap(mapping)
    }

    fn get_region_info<'res>(
        dev: &vfio::pci::Device<Self, GetRegionInfo>,
        rd: &NovaVgpuRegData<'res>,
        open_data: Pin<&Self::OpenData<'_, 'res>>,
        info: &mut RegionInfo,
        caps: &mut vfio::InfoCap,
    ) -> Result {
        dev.core_get_region_info(info, caps)?;
        if Some(info.index()) == rd.fb_bar && info.size() != 0 {
            if let Some(size) = open_data.bar1_size()? {
                info.set_size(info.size().min(size));
            }
        }
        Ok(())
    }

    fn dmabuf_len<'res>(
        rd: &NovaVgpuRegData<'res>,
        open_data: Pin<&Self::OpenData<'_, 'res>>,
        region_index: u32,
    ) -> Result<Option<u64>> {
        if Some(region_index) == rd.fb_bar {
            return open_data.bar1_size();
        }
        Ok(None)
    }

    fn reset_prepare(rd: &NovaVgpuRegData<'_>) {
        // PCI holds the device lock, and VFIO may hold its memory lock. Open and
        // close release this mutex before entering the VFIO core.
        let mut state = rd.state.lock();
        state.resetting = true;
        state.reset_error = None;
        // A VF FLR is reported to the GSP firmware, but does not release all
        // guest resources or scrub the framebuffer. That work can exceed the
        // FLR time budget and delay other vGPUs if done in the FLR handler.
        // Request it first through nova-core, which owns the PF's firmware
        // interface, to quiesce the vGPU before its VF is reset.
        //
        // While the VF is bound to this driver, PCI's prepare callback also
        // covers host sysfs function resets, in addition to VFIO ioctl and
        // config-space resets.
        // An error is recorded but cannot veto the PCI reset attempt.
        if state.active {
            if let Some(vgpu) = &rd.vgpu {
                state.reset_error = vgpu.api.reset(vgpu.gfid).err();
            }
        }
    }

    fn reset_done(rd: &NovaVgpuRegData<'_>) -> Result {
        let mut state = rd.state.lock();
        let error = state.reset_error;
        state.resetting = false;
        rd.reset_done.notify_all();
        error.map_or(Ok(()), Err)
    }
}

struct NovaVgpuDriver;

kernel::pci_device_table!(
    PCI_TABLE,
    <NovaVgpuDriver as pci::Driver>::IdInfo,
    [
        (
            pci::DeviceId::from_id_vfio_override(pci::Vendor::NVIDIA, 0x2bb3),
            (),
        ),
        (
            pci::DeviceId::from_id_vfio_override(pci::Vendor::NVIDIA, 0x2bb5),
            (),
        ),
    ]
);

#[pin_data]
struct NovaVgpuData<'bound> {
    reg: vfio::pci::Registration<'bound, NovaVgpuOps>,
}

#[vtable]
impl pci::Driver for NovaVgpuDriver {
    type IdInfo = ();
    type Data<'bound> = NovaVgpuData<'bound>;
    const ID_TABLE: pci::IdTable<Self::IdInfo> = &PCI_TABLE;
    // SAFETY: VFIO hands the DMA ownership of the device to userspace. This driver never uses
    // the kernel DMA API for its devices, directly or through helpers.
    const DRIVER_MANAGED_DMA: Option<pci::DriverManagedDma<Self>> =
        Some(unsafe { pci::DriverManagedDma::new() });

    fn probe<'bound>(
        pdev: &'bound pci::Device<Core<'_>>,
        _info: Option<&'bound Self::IdInfo>,
    ) -> impl PinInit<Self::Data<'bound>, Error> + 'bound {
        try_pin_init!(NovaVgpuData {
            reg: {
                let vgpu = match NovaCoreVfApi::handle(pdev) {
                    Ok(api) => Some(VgpuRegistration {
                        api,
                        gfid: u32::from(pdev.vf_id()?) + 1,
                    }),
                    Err(_) => None,
                };
                let fb_bar = if vgpu.is_none() {
                    None
                } else if pdev.resource_flags(0)?.contains(Flags::IORESOURCE_MEM_64) {
                    Some(2)
                } else {
                    Some(1)
                };
                // SAFETY: The registration is stored in `NovaVgpuData`, this driver's bus
                // device private data, which is never leaked.
                unsafe {
                    vfio::pci::Registration::new(
                        pdev,
                        try_pin_init!(NovaVgpuRegData {
                            pdev,
                            vgpu,
                            fb_bar,
                            state <- kernel::new_mutex!(InstanceState::default()),
                            reset_done <- kernel::new_condvar!(),
                        }),
                    )?
                }
            },
        })
    }

    fn reset_prepare<'bound>(_pdev: &pci::Device<Core<'_>>, data: Pin<&Self::Data<'bound>>) {
        data.reg.reset_prepare();
    }

    fn reset_done<'bound>(pdev: &pci::Device<Core<'_>>, data: Pin<&Self::Data<'bound>>) {
        if let Err(error) = data.reg.reset_done() {
            dev_err!(pdev, "VFIO device reset failed: {:?}\n", error);
        }
    }

    fn error_detected<'bound>(
        _pdev: &pci::Device<Core<'_>>,
        data: Pin<&Self::Data<'bound>>,
        _state: pci::ChannelState,
    ) -> pci::ErsResult {
        data.reg.error_detected()
    }
}

kernel::module_pci_driver! {
    type: NovaVgpuDriver,
    name: "nova-vgpu-vfio-pci",
    authors: [
        "Danilo Krummrich <dakr@kernel.org>",
        "Zhi Wang <zhiw@nvidia.com>",
        "Simon Song <xinmengs@nvidia.com>",
    ],
    description: "NVIDIA vGPU VFIO variant driver",
    license: "GPL v2",
}
