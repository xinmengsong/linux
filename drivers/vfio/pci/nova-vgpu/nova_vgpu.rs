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
    io::resource::Flags,
    pci,
    prelude::*,
    sync::{
        CondVar,
        Mutex,
        MutexGuard, //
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

struct NovaVgpuOpenData<'a, 'reg> {
    registration: &'a NovaVgpuRegData<'reg>,
    instance: Option<VgpuInstance<'reg>>,
}

impl<'a, 'reg> NovaVgpuOpenData<'a, 'reg> {
    fn new(
        dev: &vfio::pci::Device<NovaVgpuOps, Open>,
        rd: &'a NovaVgpuRegData<'reg>,
    ) -> Result<Self> {
        let mut state = rd.lock_instance();
        let instance = match &rd.vgpu {
            Some(vgpu) => {
                // The firmware DBDF format has a 16-bit PCI segment field.
                let segment = u16::try_from(rd.pdev.domain_nr()).map_err(|_| EOVERFLOW)?;
                let dbdf = (u32::from(segment) << 16) | u32::from(rd.pdev.dev_id());
                let vm_pid = kernel::current!().tgid().try_into()?;
                let instance = vgpu.api.open(vgpu.gfid, dbdf, vm_pid)?;
                let info = instance.type_info();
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

    fn limit_bar1(&self, buf: &mut vfio::UserBuf, position: &Position<'_>) -> Result {
        if buf.is_empty() || Some(position.region_index()) != self.registration.fb_bar {
            return Ok(());
        }
        if let Some(size) = self.bar1_size()? {
            let offset = position.region_offset();
            if offset >= size {
                return Err(EINVAL);
            }
            if size - offset < buf.len() as u64 {
                buf.truncate((size - offset) as usize);
            }
        }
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
    type RegistrationData<'reg> = NovaVgpuRegData<'reg>;
    type OpenData<'open, 'reg: 'open> = NovaVgpuOpenData<'open, 'reg>;
}

#[vtable]
impl vfio::pci::Operations for NovaVgpuOps {
    const NAME: &'static CStr = c"nova-vgpu-vfio-pci";

    fn open_device<'a, 'reg: 'a>(
        dev: &'a vfio::pci::Device<Self, Open>,
        rd: &'a NovaVgpuRegData<'reg>,
    ) -> impl PinInit<Self::OpenData<'a, 'reg>, Error> + 'a {
        NovaVgpuOpenData::new(dev, rd)
    }

    fn ioctl<'reg>(
        dev: &vfio::pci::Device<Self, Ioctl>,
        rd: &NovaVgpuRegData<'reg>,
        _open_data: Pin<&Self::OpenData<'_, 'reg>>,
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

    fn read<'reg>(
        dev: &vfio::pci::Device<Self, Read>,
        rd: &NovaVgpuRegData<'reg>,
        open_data: Pin<&Self::OpenData<'_, 'reg>>,
        buf: &mut vfio::UserBuf,
        position: &mut Position<'_>,
    ) -> Result<isize> {
        if let Some(instance) = &open_data.instance {
            if position.region_index() == vfio::pci::CONFIG_REGION_INDEX {
                let offset = position.region_offset();
                return position.with_temporary(|next| {
                    let count = dev.core_read(buf, next)?;
                    // A VF has no device ID of its own, so the core keeps it in vconfig, where
                    // it is set once at open. The core reads the subsystem ID from the hardware,
                    // as a firmware update can change it there, so replace it on every read.
                    buf.write_overlapping(
                        offset,
                        count.try_into()?,
                        u64::from(bindings::PCI_SUBSYSTEM_ID),
                        &(instance.type_info().pci_subsys_id as u16).to_le_bytes(),
                    )?;
                    if let (Some(size), Some(fb_bar)) = (open_data.bar1_size()?, rd.fb_bar) {
                        let reg = rd.state.lock().fb_bar_reg & !size.wrapping_sub(1);
                        // Byte 0 holds only the flag bits, which the core has filled in.
                        buf.write_overlapping(
                            offset,
                            count.try_into()?,
                            u64::from(bindings::PCI_BASE_ADDRESS_0) + 4 * u64::from(fb_bar) + 1,
                            &reg.to_le_bytes()[1..],
                        )?;
                    }
                    Ok(count)
                });
            }
        }
        open_data.limit_bar1(buf, position)?;
        dev.core_read(buf, position)
    }

    fn write<'reg>(
        dev: &vfio::pci::Device<Self, Write>,
        rd: &NovaVgpuRegData<'reg>,
        open_data: Pin<&Self::OpenData<'_, 'reg>>,
        buf: &mut vfio::UserBuf,
        position: &mut Position<'_>,
    ) -> Result<isize> {
        if let Some(fb_bar) = rd.fb_bar {
            if position.region_index() == vfio::pci::CONFIG_REGION_INDEX {
                let mut written = [0; 8];
                let range = buf.read_overlapping(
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
        open_data.limit_bar1(buf, position)?;
        dev.core_write(buf, position)
    }

    fn mmap<'reg>(
        dev: &vfio::pci::Device<Self, Mmap>,
        rd: &NovaVgpuRegData<'reg>,
        open_data: Pin<&Self::OpenData<'_, 'reg>>,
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

    fn get_region_info<'reg>(
        dev: &vfio::pci::Device<Self, GetRegionInfo>,
        rd: &NovaVgpuRegData<'reg>,
        open_data: Pin<&Self::OpenData<'_, 'reg>>,
        info: &mut bindings::vfio_region_info,
        caps: &mut vfio::InfoCap<'_>,
    ) -> Result {
        dev.core_get_region_info(info, caps)?;
        if Some(info.index) == rd.fb_bar && info.size != 0 {
            if let Some(size) = open_data.bar1_size()? {
                info.size = info.size.min(size);
            }
        }
        Ok(())
    }

    fn dmabuf_len<'reg>(
        rd: &NovaVgpuRegData<'reg>,
        open_data: Pin<&Self::OpenData<'_, 'reg>>,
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
    }

    fn reset_done(rd: &NovaVgpuRegData<'_>) -> Result {
        let mut state = rd.state.lock();
        // A VF FLR leaves the vGPU plugin's software state intact.
        if state.active {
            if let Some(vgpu) = &rd.vgpu {
                state.reset_error = vgpu.api.reset(vgpu.gfid).err();
            }
        }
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
                let dev = vfio::pci::Device::<NovaVgpuOps>::new(pdev)?;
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
                    vfio::pci::Registration::new::<Self>(
                        pdev,
                        &dev,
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
