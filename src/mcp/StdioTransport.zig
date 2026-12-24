//! Subprocess stdio transport for MCP servers using newline-delimited JSON-RPC.

const std = @import("std");
const builtin = @import("builtin");
const common = @import("common");
const Transport = @import("Transport.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const json_rpc = common.json_rpc;
const JsonRpcReader = json_rpc.JsonRpcReader;
const JsonRpcWriter = json_rpc.JsonRpcWriter;

const StdioTransport = @This();

pub const EnvVar = struct {
    name: []const u8,
    value: []const u8,
};

pub const Options = struct {
    command: []const u8,
    args: []const []const u8 = &.{},
    env: []const EnvVar = &.{},
    cwd: ?[]const u8 = null,
    base_environ_map: ?*const std.process.Environ.Map = null,
    stderr: std.process.SpawnOptions.StdIo = .inherit,
};

pub const InitError = error{
    InvalidEnvVarName,
} || std.process.SpawnError || Allocator.Error;

allocator: Allocator,
transport: Transport,
close_mutex: Io.Mutex,
stdin_mutex: Io.Mutex,
closed: bool,
child: std.process.Child,
stdout_file: ?Io.File,
stdin_buf: [4096]u8 = undefined,
stdout_buf: [4096]u8 = undefined,
stdin_writer: Io.File.Writer = undefined,
stdout_reader: Io.File.Reader = undefined,
json_writer: JsonRpcWriter = undefined,
json_reader: JsonRpcReader = undefined,

const vtable: Transport.VTable = .{
    .send = sendImpl,
    .receive = receiveImpl,
    .close = closeImpl,
    .deinit = deinitImpl,
};

/// Spawns the configured MCP server subprocess and returns a heap-allocated transport.
pub fn init(allocator: Allocator, io: Io, options: Options) InitError!*StdioTransport {
    const self = try allocator.create(StdioTransport);
    errdefer allocator.destroy(self);

    const argv = try allocator.alloc([]const u8, 1 + options.args.len);
    defer allocator.free(argv);
    argv[0] = options.command;
    @memcpy(argv[1..], options.args);

    var env_map = if (options.base_environ_map) |base|
        try base.clone(allocator)
    else
        std.process.Environ.Map.init(allocator);
    defer env_map.deinit();

    for (options.env) |entry| {
        if (!std.process.Environ.Map.validateKeyForPut(entry.name)) {
            return error.InvalidEnvVarName;
        }
        try env_map.put(entry.name, entry.value);
    }

    const child_cwd: std.process.Child.Cwd = if (options.cwd) |dir| .{ .path = dir } else .inherit;
    var child = try std.process.spawn(io, .{
        .argv = argv,
        .cwd = child_cwd,
        .environ_map = &env_map,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = options.stderr,
    });

    // Move stdout out immediately so `child.kill`/`child.wait` never closes it
    // while `Client`'s reader fiber may still be draining it.
    const stdout_file = child.stdout.?;
    child.stdout = null;

    self.* = .{
        .allocator = allocator,
        .transport = .{ .vtable = &vtable },
        .close_mutex = .init,
        .stdin_mutex = .init,
        .closed = false,
        .child = child,
        .stdout_file = stdout_file,
    };

    self.stdin_writer = self.child.stdin.?.writerStreaming(io, &self.stdin_buf);
    self.stdout_reader = self.stdout_file.?.readerStreaming(io, &self.stdout_buf);
    self.json_writer = JsonRpcWriter.init(allocator, &self.stdin_writer.interface);
    // MCP stdio transport is strictly newline-delimited JSON-RPC (no LSP Content-Length headers).
    self.json_reader = JsonRpcReader.initWithOptions(allocator, &self.stdout_reader.interface, .{
        .allow_headers = false,
    });

    return self;
}

/// Returns the `Transport` interface pointer for this `StdioTransport`.
pub fn asTransport(self: *StdioTransport) *Transport {
    return &self.transport;
}

/// Serializes and sends a single JSON-RPC message over the subprocess stdin pipe.
pub fn send(self: *StdioTransport, io: Io, payload: Transport.JsonPayload) Transport.Error!void {
    if (@atomicLoad(bool, &self.closed, .acquire)) return error.TransportClosed;

    try self.stdin_mutex.lock(io);
    defer self.stdin_mutex.unlock(io);

    if (@atomicLoad(bool, &self.closed, .acquire) or self.child.stdin == null) {
        return error.TransportClosed;
    }

    self.stdin_writer.err = null;
    self.json_writer.writeJsonObject(io, payload, .{ .use_headers = false }) catch |err| switch (err) {
        error.Canceled => return error.Canceled,
        error.WriteFailed => {
            if (self.stdin_writer.err) |write_err| switch (write_err) {
                error.BrokenPipe => return error.TransportClosed,
                error.Canceled => return error.Canceled,
                else => {},
            };
            return error.SendFailed;
        },
        else => return error.SendFailed,
    };
}

/// Receives and parses a single JSON-RPC 2.0 message from the subprocess stdout pipe
/// into the caller-provided `arena`.
pub fn receive(self: *StdioTransport, arena: Allocator) Transport.Error!json_rpc.IncomingMessage {
    self.stdout_reader.err = null;
    return self.json_reader.readMessage(arena) catch |err| switch (err) {
        error.EndOfStream => return error.TransportClosed,
        error.ReadFailed => {
            if (self.stdout_reader.err) |read_err| {
                if (read_err == error.Canceled) return error.Canceled;
            }
            return error.ReceiveFailed;
        },
        error.OutOfMemory => return error.OutOfMemory,
        error.MessageTooLarge => return error.ReceiveFailed,
        else => return error.InvalidMessage,
    };
}

/// Idempotently closes stdin, gives the child a brief grace period to exit cleanly,
/// and falls back to SIGTERM then SIGKILL on POSIX (or `child.kill` on non-POSIX)
/// to reap the child process without deadlocking.
pub fn close(self: *StdioTransport, io: Io) void {
    const old_cancel_protect = io.swapCancelProtection(.blocked);
    defer _ = io.swapCancelProtection(old_cancel_protect);

    self.close_mutex.lockUncancelable(io);
    defer self.close_mutex.unlock(io);

    if (self.closed) return;
    @atomicStore(bool, &self.closed, true, .release);

    var reaped = false;
    var locked = self.stdin_mutex.tryLock();
    if (!locked) {
        if (builtin.os.tag != .windows and builtin.os.tag != .wasi) {
            if (self.child.id) |pid| {
                // A concurrent `send` is actively writing; ask the child to exit
                // with SIGTERM first, polling both `waitpid` and `stdin_mutex`.
                _ = std.posix.system.kill(pid, .TERM);
                for (0..20) |_| {
                    if (!reaped and reapChildNoHangPosix(pid)) {
                        reaped = true;
                    }
                    if (self.stdin_mutex.tryLock()) {
                        locked = true;
                        break;
                    }
                    io.sleep(.fromMilliseconds(5), .awake) catch {};
                }
                if (!locked) {
                    // Child ignored SIGTERM while pipe write is blocked; force SIGKILL
                    // so the pipe breaks (EPIPE) and `send` releases `stdin_mutex`.
                    if (!reaped) {
                        _ = std.posix.system.kill(pid, .KILL);
                    }
                    self.stdin_mutex.lockUncancelable(io);
                    locked = true;
                }
            } else {
                self.stdin_mutex.lockUncancelable(io);
                locked = true;
            }
        } else {
            self.stdin_mutex.lockUncancelable(io);
            locked = true;
        }
    }

    if (locked) {
        defer self.stdin_mutex.unlock(io);
        if (self.child.stdin) |stdin_file| {
            stdin_file.close(io);
            self.child.stdin = null;
        }
    }

    if (reaped) {
        if (self.child.stderr) |stderr_file| {
            stderr_file.close(io);
            self.child.stderr = null;
        }
        self.child.id = null;
        return;
    }

    if (self.child.id != null) {
        if (builtin.os.tag != .windows and builtin.os.tag != .wasi) {
            const pid = self.child.id.?;
            // 1. Wait briefly for clean EOF exit after closing stdin (~200ms).
            for (0..40) |_| {
                if (reapChildNoHangPosix(pid)) {
                    reaped = true;
                    break;
                }
                io.sleep(.fromMilliseconds(5), .awake) catch {};
            }

            // 2. Escalate to SIGTERM (~50ms grace).
            if (!reaped) {
                _ = std.posix.system.kill(pid, .TERM);
                for (0..10) |_| {
                    if (reapChildNoHangPosix(pid)) {
                        reaped = true;
                        break;
                    }
                    io.sleep(.fromMilliseconds(5), .awake) catch {};
                }
            }

            // 3. Escalate to uncatchable SIGKILL and reap synchronously.
            if (!reaped) {
                _ = std.posix.system.kill(pid, .KILL);
                reapChildBlockingPosix(pid);
            }

            if (self.child.stderr) |stderr_file| {
                stderr_file.close(io);
                self.child.stderr = null;
            }
            self.child.id = null;
            return;
        }

        self.child.kill(io);
    }
}

fn reapChildNoHangPosix(pid: std.posix.pid_t) bool {
    var status: if (builtin.link_libc) c_int else i32 = undefined;
    while (true) {
        const rc = std.posix.system.waitpid(pid, &status, std.posix.W.NOHANG);
        switch (std.posix.errno(rc)) {
            .SUCCESS => return rc > 0,
            .INTR => continue,
            .CHILD => return true,
            else => return false,
        }
    }
}

fn reapChildBlockingPosix(pid: std.posix.pid_t) void {
    var status: if (builtin.link_libc) c_int else i32 = undefined;
    while (true) {
        const rc = std.posix.system.waitpid(pid, &status, 0);
        switch (std.posix.errno(rc)) {
            .SUCCESS, .CHILD => return,
            .INTR => continue,
            else => return,
        }
    }
}

/// Closes the transport (if still open), closes `stdout_file`, and frees all resources.
pub fn deinit(self: *StdioTransport, io: Io) void {
    self.close(io);
    if (self.stdout_file) |stdout_file| {
        stdout_file.close(io);
        self.stdout_file = null;
    }
    self.json_reader.deinit();
    self.json_writer.deinit();
    self.allocator.destroy(self);
}

fn sendImpl(transport: *Transport, io: Io, payload: Transport.JsonPayload) Transport.Error!void {
    const self: *StdioTransport = @fieldParentPtr("transport", transport);
    return self.send(io, payload);
}

fn receiveImpl(transport: *Transport, arena: Allocator) Transport.Error!json_rpc.IncomingMessage {
    const self: *StdioTransport = @fieldParentPtr("transport", transport);
    return self.receive(arena);
}

fn closeImpl(transport: *Transport, io: Io) void {
    const self: *StdioTransport = @fieldParentPtr("transport", transport);
    self.close(io);
}

fn deinitImpl(transport: *Transport, io: Io) void {
    const self: *StdioTransport = @fieldParentPtr("transport", transport);
    self.deinit(io);
}

fn testHelperExe() []const u8 {
    const opts = @import("test_options");
    return comptime if (std.fs.path.isAbsolute(opts.test_helper_exe))
        opts.test_helper_exe
    else
        opts.build_root ++ std.fs.path.sep_str ++ opts.test_helper_exe;
}

test "StdioTransport rejects invalid env var name" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectError(error.InvalidEnvVarName, StdioTransport.init(allocator, io, .{
        .command = testHelperExe(),
        .args = &.{ "exit", "0" },
        .env = &.{.{ .name = "BAD=KEY", .value = "1" }},
        .stderr = .ignore,
    }));

    try std.testing.expectError(error.InvalidEnvVarName, StdioTransport.init(allocator, io, .{
        .command = testHelperExe(),
        .args = &.{ "exit", "0" },
        .env = &.{.{ .name = "", .value = "1" }},
        .stderr = .ignore,
    }));
}

test "StdioTransport env inheritance, overrides, cwd, and clean EOF shutdown" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, allocator);
    defer allocator.free(tmp_path);

    var base_map = std.process.Environ.Map.init(allocator);
    defer base_map.deinit();
    try base_map.put("BASE_ONLY", "from_base");
    try base_map.put("OVERRIDE_ME", "old");

    const transport = try StdioTransport.init(allocator, io, .{
        .command = testHelperExe(),
        .args = &.{"stdio-echo"},
        .env = &.{.{ .name = "OVERRIDE_ME", .value = "new" }},
        .cwd = tmp_path,
        .base_environ_map = &base_map,
        .stderr = .ignore,
    });
    defer transport.deinit(io);

    const EchoParams = struct { hello: []const u8 };
    try transport.asTransport().sendRequest(io, .{ .integer = 1 }, @as([]const u8, "echo"), EchoParams{ .hello = "world" });

    var recv_arena = std.heap.ArenaAllocator.init(allocator);
    defer recv_arena.deinit();

    // First line is non-JSON -> InvalidMessage without closing transport
    try std.testing.expectError(error.InvalidMessage, transport.receive(recv_arena.allocator()));
    _ = recv_arena.reset(.retain_capacity);

    const reply = try transport.receive(recv_arena.allocator());

    try std.testing.expect(reply == .response);
    try std.testing.expect(reply.response.id.eql(.{ .integer = 1 }));
    const res_obj = reply.response.payload.result.object;

    try std.testing.expectEqualStrings("from_base", res_obj.get("base").?.string);
    try std.testing.expectEqualStrings("new", res_obj.get("ovr").?.string);
    try std.testing.expectEqualStrings(tmp_path, res_obj.get("cwd").?.string);
    const echo_obj = res_obj.get("echo").?.object;
    try std.testing.expectEqualStrings("echo", echo_obj.get("method").?.string);
    try std.testing.expectEqualStrings("world", echo_obj.get("params").?.object.get("hello").?.string);

    // Clean EOF after child exits
    try std.testing.expectError(error.TransportClosed, transport.receive(recv_arena.allocator()));
}

test "StdioTransport forced kill on hung subprocess leaves no leaked child or memory" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const transport = try StdioTransport.init(allocator, io, .{
        .command = testHelperExe(),
        .args = &.{ "sleep", "30000" },
        .stderr = .ignore,
    });
    // Calling close/deinit must terminate and reap the hung subprocess promptly.
    if (builtin.os.tag != .windows and builtin.os.tag != .wasi) {
        const pid = transport.child.id.?;
        transport.deinit(io);

        // Verify pid is no longer a reapable/live child (waitpid returns ECHILD).
        var status: if (builtin.link_libc) c_int else i32 = undefined;
        const rc = std.posix.system.waitpid(pid, &status, std.posix.W.NOHANG);
        try std.testing.expectEqual(std.posix.E.CHILD, std.posix.errno(rc));
    } else {
        try std.testing.expect(transport.child.id != null);
        transport.deinit(io);
    }
}

test "StdioTransport escalates to SIGKILL on SIGTERM-ignoring subprocess without deadlock" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const transport = try StdioTransport.init(allocator, io, .{
        .command = testHelperExe(),
        .args = &.{"ignore-term"},
        .stderr = .ignore,
    });
    const pid = transport.child.id.?;

    transport.deinit(io);

    var status: if (builtin.link_libc) c_int else i32 = undefined;
    const rc = std.posix.system.waitpid(pid, &status, std.posix.W.NOHANG);
    try std.testing.expectEqual(std.posix.E.CHILD, std.posix.errno(rc));
}

test "StdioTransport close unblocks concurrent send on full pipe to SIGTERM-ignoring subprocess" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const transport = try StdioTransport.init(allocator, io, .{
        .command = testHelperExe(),
        .args = &.{"ignore-term"},
        .stderr = .ignore,
    });
    defer transport.deinit(io);
    const pid = transport.child.id.?;

    const payload = try allocator.alloc(u8, 256 * 1024);
    defer allocator.free(payload);
    @memset(payload, 'x');

    const Sender = struct {
        fn run(t: *StdioTransport, task_io: Io, data: []const u8) Transport.Error!void {
            return t.asTransport().sendNotification(task_io, @as([]const u8, "blob"), struct { data: []const u8 }{ .data = data });
        }
    };

    var send_fut = try io.concurrent(Sender.run, .{ transport, io, payload });
    var awaited = false;
    defer if (!awaited) {
        _ = send_fut.cancel(io) catch {};
    };

    // Give the concurrent sender a moment to fill the OS pipe buffer and block in write.
    try io.sleep(.fromMilliseconds(30), .awake);

    transport.close(io);

    awaited = true;
    const send_res = send_fut.await(io);
    try std.testing.expect(send_res == error.SendFailed or send_res == error.TransportClosed);

    var status: if (builtin.link_libc) c_int else i32 = undefined;
    const rc = std.posix.system.waitpid(pid, &status, std.posix.W.NOHANG);
    try std.testing.expectEqual(std.posix.E.CHILD, std.posix.errno(rc));
}

test "StdioTransport rejects Content-Length headers and oversized lines" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Content-Length header framing is rejected as InvalidMessage (newline-only MCP stdio)
    {
        const transport = try StdioTransport.init(allocator, io, .{
            .command = testHelperExe(),
            .args = &.{ "raw", "content-length" },
            .stderr = .ignore,
        });
        defer transport.deinit(io);
        try std.testing.expectError(error.InvalidMessage, transport.receive(allocator));
    }

    // 2. Oversized line returns ReceiveFailed
    {
        const transport = try StdioTransport.init(allocator, io, .{
            .command = testHelperExe(),
            .args = &.{ "raw", "oversized" },
            .stderr = .ignore,
        });
        defer transport.deinit(io);
        transport.json_reader.options.max_message_bytes = 32;
        try std.testing.expectError(error.ReceiveFailed, transport.receive(allocator));
    }
}

test "StdioTransport send returns TransportClosed after subprocess exits" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const transport = try StdioTransport.init(allocator, io, .{
        .command = testHelperExe(),
        .args = &.{ "exit", "0" },
        .stderr = .ignore,
    });
    defer transport.deinit(io);

    var recv_arena = std.heap.ArenaAllocator.init(allocator);
    defer recv_arena.deinit();

    // Wait for stdout EOF to observe subprocess exit. On Windows, the kernel may close
    // the exiting child's stdout handle slightly before its stdin handle, so retry briefly
    // until writes hit BrokenPipe -> error.TransportClosed.
    try std.testing.expectError(error.TransportClosed, transport.receive(recv_arena.allocator()));

    const PingParams = struct { msg: []const u8 };
    var saw_closed = false;
    for (0..200) |_| {
        if (transport.asTransport().sendNotification(io, @as([]const u8, "ping"), PingParams{ .msg = "hi" })) |_| {
            try io.sleep(.fromMilliseconds(5), .awake);
        } else |err| {
            try std.testing.expectEqual(error.TransportClosed, err);
            saw_closed = true;
            break;
        }
    }
    try std.testing.expect(saw_closed);
}
