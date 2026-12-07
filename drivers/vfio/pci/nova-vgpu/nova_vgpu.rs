// SPDX-License-Identifier: GPL-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

//! NVIDIA vGPU VFIO variant driver.
//!
//! Nova VFs own an instance between the first VFIO open and last close. Other
//! matching devices use ordinary PCI passthrough.

use kernel::{
    bindings,
    device::{
        Bound,
        Core, //
    },
    io::{
        resource::Flags,
        Io, //
    },
    pci,
    prelude::*,
    sync::{
        CondVar,
        Mutex,
        MutexGuard, //
    },
    uaccess::{
        UserSlice,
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

/// A vendor-specific PCI capability that tells the guest driver the size of the vGPU's BAR1.
///
/// The guest is shown the framebuffer BAR of the VF, which is larger than the BAR1 of the
/// vGPU. The part beyond the vGPU's is excluded from every access, but the guest has no way
/// to see that from the BAR. A guest driver that knows this capability can limit itself.
///
/// Layout, 12 bytes: capability ID `PCI_CAP_ID_VNDR`, next pointer, length, the signature
/// `"VB"`, a version, two reserved bytes, and the size of the vGPU's BAR1 in MiB as a
/// little-endian `u32`.
///
/// Only reads are overridden: a write to these bytes goes to the device, as before.
struct Bar1SizeCap {
    /// Config space offset of the next pointer of the device's last capability.
    link: u8,
    data: [u8; Self::LEN],
}

impl Bar1SizeCap {
    /// Config space offset of the capability: the end of the standard config space.
    const POS: u8 = 0xf4;
    const LEN: usize = 12;
    /// The most capabilities that fit in the standard config space.
    const MAX_CAPS: usize = 48;

    /// Returns the capability for a BAR1 of `bar1_mib` MiB, or `None` if it is not known
    /// that the config space of `pdev` has room for it.
    fn new(pdev: &pci::Device<Bound>, bar1_mib: u64) -> Result<Option<Self>> {
        let cfg = pdev.config_space();
        // Only use the place if the device has nothing there.
        for i in 0..Self::LEN {
            if cfg.try_read8(usize::from(Self::POS) + i)? != 0 {
                return Ok(None);
            }
        }

        // Find the last capability. Only accept a list of capabilities whose extent is known,
        // so that none of them owns the place, and which the VFIO PCI core shows to userspace.
        let mut pos = cfg.try_read8(bindings::PCI_CAPABILITY_LIST as usize)? & !3;
        let mut link = None;
        let mut caps = 0;
        while pos != 0 {
            caps += 1;
            if pos < 0x40 || caps > Self::MAX_CAPS {
                return Ok(None);
            }
            let len = match u32::from(cfg.try_read8(usize::from(pos))?) {
                // PCI_CAP_EXP_ENDPOINT_SIZEOF_V2
                bindings::PCI_CAP_ID_EXP => 0x3c,
                // PCI_CAP_MSIX_SIZEOF
                bindings::PCI_CAP_ID_MSIX => 12,
                bindings::PCI_CAP_ID_VNDR => usize::from(cfg.try_read8(usize::from(pos) + 2)?),
                _ => return Ok(None),
            };
            if usize::from(pos) + len > usize::from(Self::POS) {
                return Ok(None);
            }
            link = Some(pos + 1);
            pos = cfg.try_read8(usize::from(pos) + 1)? & !3;
        }
        let Some(link) = link else {
            return Ok(None);
        };

        let mut data = [0; Self::LEN];
        data[0] = bindings::PCI_CAP_ID_VNDR as u8;
        data[2] = Self::LEN as u8;
        data[3] = b'V';
        data[4] = b'B';
        data[5] = 1;
        data[8..].copy_from_slice(
            &u32::try_from(bar1_mib)
                .map_err(|_| EOVERFLOW)?
                .to_le_bytes(),
        );
        Ok(Some(Self { link, data }))
    }
}

struct NovaVgpuOpenData<'a, 'res> {
    registration: &'a NovaVgpuRegData<'res>,
    instance: Option<VgpuInstance<'res>>,
    bar1_cap: Option<Bar1SizeCap>,
}

impl<'a, 'res> NovaVgpuOpenData<'a, 'res> {
    fn new(
        dev: &vfio::pci::Device<NovaVgpuOps, Open>,
        rd: &'a NovaVgpuRegData<'res>,
    ) -> Result<Self> {
        let mut state = rd.lock_instance();
        let (instance, bar1_cap) = match &rd.vgpu {
            Some(vgpu) => {
                let mut bar1_cap = None;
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
                // The guest sees the VF's physical framebuffer BAR. The vGPU implements only
                // its first `bar1_length` MiB, so keep userspace away from the rest.
                if let Some(fb_bar) = rd.fb_bar {
                    let physical = rd.pdev.resource_len(fb_bar)?;
                    let size = info.bar1_length.checked_mul(1 << 20).ok_or(EOVERFLOW)?;
                    if size < physical {
                        dev.exclude_range(
                            fb_bar,
                            size,
                            physical - size,
                            vfio::pci::EXCLUDE_MMAP
                                | vfio::pci::EXCLUDE_READ
                                | vfio::pci::EXCLUDE_WRITE,
                        )?;
                        bar1_cap = Bar1SizeCap::new(rd.pdev, info.bar1_length)?;
                    }
                }
                state.active = true;
                state.reset_error = None;
                (Some(instance), bar1_cap)
            }
            None => (None, None),
        };
        Ok(Self {
            registration: rd,
            instance,
            bar1_cap,
        })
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
        _open_data: Pin<&Self::OpenData<'_, 'res>>,
        cmd: u32,
        arg: usize,
    ) -> Result<isize> {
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
        _rd: &NovaVgpuRegData<'res>,
        open_data: Pin<&Self::OpenData<'_, 'res>>,
        buf: UserSlice,
        position: &mut Position<'_>,
    ) -> Result<isize> {
        let writer = buf.writer();
        if let Some(instance) = &open_data.instance {
            if position.region_index() == vfio::pci::CONFIG_REGION_INDEX {
                let offset = position.region_offset();
                return position.with_temporary(|next| {
                    let count = dev.core_read(&writer, next)?;
                    let mut overrides = ReadOverride::new(writer, offset, count.try_into()?);
                    // A VF has no device ID of its own, so the core keeps it in vconfig, where
                    // it is set once at open. The core reads the subsystem ID from the hardware,
                    // as a firmware update can change it there, so replace it on every read.
                    overrides.apply(
                        u64::from(bindings::PCI_SUBSYSTEM_ID),
                        &(instance.type_info().pci_subsys_id as u16).to_le_bytes(),
                    )?;
                    // Append the capability to the list of the device. Both offsets are above
                    // the subsystem ID, and the capability is above every other one.
                    if let Some(cap) = &open_data.bar1_cap {
                        overrides.apply(u64::from(cap.link), &[Bar1SizeCap::POS])?;
                        overrides.apply(u64::from(Bar1SizeCap::POS), &cap.data)?;
                    }
                    Ok(count)
                });
            }
        }
        dev.core_read(&writer, position)
    }

    fn write<'res>(
        dev: &vfio::pci::Device<Self, Write>,
        _rd: &NovaVgpuRegData<'res>,
        _open_data: Pin<&Self::OpenData<'_, 'res>>,
        buf: UserSlice,
        position: &mut Position<'_>,
    ) -> Result<isize> {
        dev.core_write(&buf.reader(), position)
    }

    fn mmap<'res>(
        dev: &vfio::pci::Device<Self, Mmap>,
        _rd: &NovaVgpuRegData<'res>,
        _open_data: Pin<&Self::OpenData<'_, 'res>>,
        mapping: &mut Mapping<'_>,
    ) -> Result {
        dev.core_mmap(mapping)
    }

    fn get_region_info<'res>(
        dev: &vfio::pci::Device<Self, GetRegionInfo>,
        _rd: &NovaVgpuRegData<'res>,
        _open_data: Pin<&Self::OpenData<'_, 'res>>,
        info: &mut RegionInfo,
        caps: &mut vfio::InfoCap,
    ) -> Result {
        dev.core_get_region_info(info, caps)
    }

    // Keeps dma-buf export available; the VFIO PCI core applies the excluded range.
    fn dmabuf_len<'res>(
        _rd: &NovaVgpuRegData<'res>,
        _open_data: Pin<&Self::OpenData<'_, 'res>>,
        _region_index: u32,
    ) -> Result<Option<u64>> {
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
