//! Shared JSON-RPC 2.0 framing and wire types.

const std = @import("std");

pub const JsonRpcReader = @import("JsonRpcReader.zig");
pub const JsonRpcWriter = @import("JsonRpcWriter.zig");
pub const types = @import("types.zig");

pub const RequestId = types.RequestId;
pub const ErrorCode = types.ErrorCode;
pub const Error = types.Error;
pub const Request = types.Request;
pub const Notification = types.Notification;
pub const ResultResponse = types.ResultResponse;
pub const ErrorResponse = types.ErrorResponse;
pub const IncomingMessage = types.IncomingMessage;
pub const ParseMessageError = types.ParseMessageError;
pub const ParsedMessage = types.ParsedMessage;
pub const parseIncomingMessage = types.parseIncomingMessage;

test {
    std.testing.refAllDecls(@This());
}
