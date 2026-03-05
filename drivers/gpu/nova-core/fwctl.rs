// SPDX-License-Identifier: GPL-2.0

//! fwctl driver for nova-core GMC API pass-through.

use core::convert::Infallible;

use kernel::{
    fwctl::{
        self,
        DeviceType,
        FwRpcResponse,
        RpcScope, //
    },
    prelude::*,
    transmute::{
        AsBytes,
        FromBytes, //
    },
    uapi, //
};

use crate::gsp::{
    cmdq::{
        gmc::{
            CommandPayload,
            CommandToGsp,
            MessageFromGsp,
            MessagePayload, //
        },
        Cmdq,
    },
    GmcCommandId,
};

/// Resources used by fwctl callbacks while the GPU is bound.
#[pin_data]
pub(crate) struct NovaCoreFwCtlData<'a> {
    cmdq: &'a Cmdq<'a>,
}

impl<'a> NovaCoreFwCtlData<'a> {
    pub(crate) fn new(cmdq: &'a Cmdq<'a>) -> impl PinInit<Self, Error> {
        try_pin_init!(Self { cmdq })
    }
}

/// Per-file fwctl context for nova-core.
#[pin_data]
pub(crate) struct NovaCoreFwCtl {}

impl fwctl::Operations for NovaCoreFwCtl {
    type RegistrationData<'a> = NovaCoreFwCtlData<'a>;

    const DEVICE_TYPE: DeviceType = DeviceType::NovaCore;

    fn open<'a>(
        _device: &fwctl::Device<Self>,
        _reg_data: &Self::RegistrationData<'a>,
    ) -> impl PinInit<Self, Error> {
        try_pin_init!(Self {})
    }

    fn fw_rpc<'a>(
        _this: Pin<&Self>,
        _device: &fwctl::Device<Self>,
        reg_data: &Self::RegistrationData<'a>,
        scope: RpcScope,
        rpc_buf: &mut [u8],
        _max_output_len: usize,
    ) -> Result<FwRpcResponse, Error> {
        let (mut header, payload) = RpcHeader::from_bytes_copy_prefix(rpc_buf).ok_or(EINVAL)?;
        let command_id = header.0.command_id;

        if header.0.status != 0 {
            return Err(EINVAL);
        }
        if !matches!(scope, RpcScope::Configuration) {
            return Err(EPERM);
        }

        let header_len = size_of::<RpcHeader>();
        match send_command(reg_data.cmdq, command_id, payload)? {
            Ok(Response(mut out)) => {
                out[..header_len].copy_from_slice(header.as_bytes());
                Ok(FwRpcResponse::NewBuffer(out))
            }
            Err(status) => {
                header.0.status = status;
                rpc_buf[..header_len].copy_from_slice(header.as_bytes());
                Ok(FwRpcResponse::InPlace(header_len))
            }
        }
    }
}

/// UAPI request/response header copied independently of the input buffer's alignment.
#[repr(transparent)]
struct RpcHeader(uapi::fwctl_rpc_nova_core);

// SAFETY: The UAPI structure only contains two `u32` fields, so all bit patterns are valid
// and it has no interior mutability.
unsafe impl FromBytes for RpcHeader {}

// SAFETY: The UAPI structure is `repr(C)` with two consecutive `u32` fields and no padding.
// The wrapper is transparent and contains no kernel pointers or interior mutability.
unsafe impl AsBytes for RpcHeader {}

const GSP_GMC_MAX_RESPONSE_SIZE: usize = 16_384;

/// FWCTL output buffer with space for the header followed by the firmware reply.
struct Response(KVVec<u8>);

impl MessageFromGsp for Response {
    type InitError = Error;

    fn read(payload: &mut MessagePayload<'_>) -> Result<Self> {
        let reply_len = payload.len();
        if reply_len > GSP_GMC_MAX_RESPONSE_SIZE {
            return Err(EMSGSIZE);
        }

        let header_len = size_of::<RpcHeader>();
        let mut out = KVVec::zeroed(header_len + reply_len, GFP_KERNEL)?;
        payload.read_exact(&mut out[header_len..])?;
        Ok(Self(out))
    }
}

// Define typed requests and the exact command allowlist together.
macro_rules! fwctl_commands {
    ($($command:ident),+ $(,)?) => {
        $(
            struct $command<'a>(&'a [u8]);

            impl CommandToGsp for $command<'_> {
                const COMMAND: GmcCommandId = GmcCommandId::$command;
                type Command = ();
                type Reply = Response;
                const MAX_REPLY_SIZE: u32 = cv!(GSP_GMC_MAX_RESPONSE_SIZE);
                type InitError = Infallible;

                fn init(&self) -> impl Init<Self::Command, Self::InitError> {
                    pin_init::init_zeroed()
                }

                fn variable_payload_len(&self) -> usize {
                    self.0.len()
                }

                fn init_variable_payload(&self, dst: &mut CommandPayload<'_>) -> Result {
                    dst.write_all(self.0)
                }
            }
        )+

        fn send_command(
            cmdq: &Cmdq<'_>,
            command_id: u32,
            payload: &[u8],
        ) -> Result<Result<Response, u32>> {
            // CAST: `GmcCommandId` is `repr(u32)`, so these casts are lossless.
            match command_id {
                $(
                    id if id == GmcCommandId::$command as u32 => cmdq
                        .send_gmc_command($command(payload), |_| Ok(())),
                )+
                _ => Err(EPERM),
            }
        }
    };
}

fwctl_commands! {
    AddVgpuType,
    QuerySupportedVgpuTypes,
    QueryCreatableVgpuTypes,
    AssignVgpuType,
    DeassignVgpuType,
    QueryVgpuProperties,
    QueryAssignedVfVgpuType,
}
