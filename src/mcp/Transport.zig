//! Pluggable message-oriented transport interface for MCP clients.

const std = @import("std");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const Transport = @This();

pub const Error = error{
    TransportClosed,
    SendFailed,
    ReceiveFailed,
} || Allocator.Error || Io.Cancelable;

vtable: *const VTable,

pub const VTable = struct {
    send: *const fn (self: *Transport, io: Io, message: []const u8) Error!void,
    receive: *const fn (self: *Transport, allocator: Allocator) Error![]u8,
    close: *const fn (self: *Transport, io: Io) void,
    deinit: *const fn (self: *Transport, io: Io) void,
};

/// Sends a single serialized JSON-RPC message over the transport.
pub fn send(self: *Transport, io: Io, message: []const u8) Error!void {
    return self.vtable.send(self, io, message);
}

/// Receives the next raw JSON-RPC message, allocating it with `allocator`.
/// Returns `error.TransportClosed` on clean EOF.
pub fn receive(self: *Transport, allocator: Allocator) Error![]u8 {
    return self.vtable.receive(self, allocator);
}

/// Idempotently closes the transport and unblocks any active `receive` call.
pub fn close(self: *Transport, io: Io) void {
    self.vtable.close(self, io);
}

/// Closes the transport (if still open) and frees all transport resources.
pub fn deinit(self: *Transport, io: Io) void {
    self.vtable.deinit(self, io);
}
