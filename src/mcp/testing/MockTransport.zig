//! In-memory mock `mcp.Transport` for testing MCP clients without spawning subprocesses.

const std = @import("std");
const common = @import("common");
const Transport = @import("../Transport.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const json_rpc = common.json_rpc;

const MockTransport = @This();

allocator: Allocator,
io: Io,
transport: Transport,
mutex: Io.Mutex = .init,
recv_cond: Io.Condition = .init,
sent_cond: Io.Condition = .init,
closed: bool = false,
sent: std.ArrayList([]u8) = .empty,
inbox: std.ArrayList([]u8) = .empty,

const vtable: Transport.VTable = .{
    .send = sendImpl,
    .receive = receiveImpl,
    .close = closeImpl,
    .deinit = deinitImpl,
};

/// Initializes a new in-memory `MockTransport`.
/// Call `transport.deinit(io)` when done.
pub fn init(allocator: Allocator, io: Io) MockTransport {
    return .{
        .allocator = allocator,
        .io = io,
        .transport = .{ .vtable = &vtable },
    };
}

/// Pushes a raw JSON-RPC message into the incoming queue to be returned by `receive`.
pub fn pushIncoming(self: *MockTransport, io: Io, msg: []const u8) !void {
    const copy = try self.allocator.dupe(u8, msg);
    errdefer self.allocator.free(copy);

    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    try self.inbox.append(self.allocator, copy);
    self.recv_cond.signal(io);
}

/// Blocks until a message has been sent through the transport and returns the serialized JSON.
/// Caller owns the returned slice and must free it with `self.allocator`.
pub fn popSentWait(self: *MockTransport, io: Io) ![]u8 {
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    while (self.sent.items.len == 0) {
        if (self.closed) return error.TransportClosed;
        try self.sent_cond.wait(io, &self.mutex);
    }
    return self.sent.orderedRemove(0);
}

fn sendImpl(t: *Transport, io: Io, payload: Transport.JsonPayload) Transport.Error!void {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    const copy = try common.json.stringifyAlloc(self.allocator, payload, .{});
    errdefer self.allocator.free(copy);

    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    if (self.closed) {
        self.allocator.free(copy);
        return error.TransportClosed;
    }
    try self.sent.append(self.allocator, copy);
    self.sent_cond.signal(io);
}

fn receiveImpl(t: *Transport, allocator: Allocator) Transport.Error!json_rpc.ParsedMessage {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    const io = self.io;

    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);

    while (self.inbox.items.len == 0) {
        if (self.closed) return error.TransportClosed;
        try self.recv_cond.wait(io, &self.mutex);
    }

    const raw = self.inbox.orderedRemove(0);
    defer self.allocator.free(raw);

    var parsed = std.json.parseFromSlice(
        std.json.Value,
        allocator,
        raw,
        .{ .allocate = .alloc_always },
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMessage,
    };
    errdefer parsed.deinit();

    const message = json_rpc.parseIncomingMessage(parsed.value) catch return error.InvalidMessage;
    return .{
        .parsed = parsed,
        .message = message,
    };
}

fn closeImpl(t: *Transport, io: Io) void {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    self.closed = true;
    self.recv_cond.broadcast(io);
    self.sent_cond.broadcast(io);
}

fn deinitImpl(t: *Transport, io: Io) void {
    const self: *MockTransport = @fieldParentPtr("transport", t);
    closeImpl(t, io);
    for (self.sent.items) |s| self.allocator.free(s);
    self.sent.deinit(self.allocator);
    for (self.inbox.items) |m| self.allocator.free(m);
    self.inbox.deinit(self.allocator);
}
