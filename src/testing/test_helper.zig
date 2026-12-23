//! Self-contained test helper executable replacing external `sh`/coreutils in tests.
//! Compiled only for test and coverage builds via `build.zig`.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) {
        std.process.exit(2);
    }

    const cmd = args[1];
    const rest = args[2..];

    if (std.mem.eql(u8, cmd, "echo")) {
        try cmdEcho(io, rest);
    } else if (std.mem.eql(u8, cmd, "stderr-exit")) {
        try cmdStderrExit(io, rest);
    } else if (std.mem.eql(u8, cmd, "exit")) {
        const code: u8 = if (rest.len >= 1) std.fmt.parseInt(u8, rest[0], 10) catch 1 else 0;
        std.process.exit(code);
    } else if (std.mem.eql(u8, cmd, "sleep")) {
        const ms: i64 = if (rest.len >= 1) std.fmt.parseInt(i64, rest[0], 10) catch 1000 else 1000;
        try io.sleep(.fromMilliseconds(ms), .awake);
    } else if (std.mem.eql(u8, cmd, "chatty-sleep")) {
        try cmdChattySleep(io, rest);
    } else if (std.mem.eql(u8, cmd, "lines")) {
        try cmdLines(io, rest);
    } else if (std.mem.eql(u8, cmd, "bytes")) {
        try cmdBytes(io, rest);
    } else if (std.mem.eql(u8, cmd, "non-utf8")) {
        try writeAllStdout(io, "hello \xff\xfe world");
    } else if (std.mem.eql(u8, cmd, "print-env")) {
        try cmdPrintEnv(io, init.environ_map, rest);
    } else if (std.mem.eql(u8, cmd, "print-cwd")) {
        try cmdPrintCwd(allocator, io);
    } else if (std.mem.eql(u8, cmd, "raw")) {
        try cmdRaw(io, rest);
    } else if (std.mem.eql(u8, cmd, "ignore-term")) {
        try cmdIgnoreTerm(io);
    } else if (std.mem.eql(u8, cmd, "stdio-echo")) {
        try cmdStdioEcho(allocator, io, init.environ_map);
    } else if (std.mem.eql(u8, cmd, "mcp-mock")) {
        try cmdMcpMock(allocator, io, init.environ_map, rest);
    } else {
        std.process.exit(2);
    }
}

fn writeAllStdout(io: Io, data: []const u8) !void {
    var buf: [4096]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.writeAll(data);
    try w.interface.flush();
}

fn cmdEcho(io: Io, args: []const []const u8) !void {
    var no_newline = false;
    var start: usize = 0;
    if (args.len > 0 and std.mem.eql(u8, args[0], "--no-newline")) {
        no_newline = true;
        start = 1;
    }

    var buf: [4096]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(io, &buf);
    for (args[start..], 0..) |arg, i| {
        if (i > 0) try w.interface.writeByte(' ');
        try w.interface.writeAll(arg);
    }
    if (!no_newline) try w.interface.writeByte('\n');
    try w.interface.flush();
}

fn cmdStderrExit(io: Io, args: []const []const u8) !void {
    const code: u8 = if (args.len >= 1) std.fmt.parseInt(u8, args[0], 10) catch 1 else 1;
    var buf: [4096]u8 = undefined;
    var w = Io.File.stderr().writerStreaming(io, &buf);
    if (args.len > 1) {
        for (args[1..], 0..) |arg, i| {
            if (i > 0) try w.interface.writeByte(' ');
            try w.interface.writeAll(arg);
        }
        try w.interface.writeByte('\n');
        try w.interface.flush();
    }
    std.process.exit(code);
}

fn cmdChattySleep(io: Io, args: []const []const u8) !void {
    const count: usize = if (args.len >= 1) std.fmt.parseInt(usize, args[0], 10) catch 10 else 10;
    const interval_ms: i64 = if (args.len >= 2) std.fmt.parseInt(i64, args[1], 10) catch 30 else 30;

    var buf: [256]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(io, &buf);
    for (1..count + 1) |i| {
        try w.interface.print("{d}\n", .{i});
        try w.interface.flush();
        try io.sleep(.fromMilliseconds(interval_ms), .awake);
    }
}

fn cmdLines(io: Io, args: []const []const u8) !void {
    const count: usize = if (args.len >= 1) std.fmt.parseInt(usize, args[0], 10) catch 0 else 0;
    var buf: [4096]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(io, &buf);
    for (1..count + 1) |i| {
        try w.interface.print("line {d}\n", .{i});
    }
    try w.interface.flush();
}

fn cmdBytes(io: Io, args: []const []const u8) !void {
    const count: usize = if (args.len >= 1) std.fmt.parseInt(usize, args[0], 10) catch 0 else 0;
    const fill: u8 = if (args.len >= 2 and args[1].len > 0) args[1][0] else 'a';

    var chunk: [4096]u8 = @splat(fill);
    var out_buf: [4096]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(io, &out_buf);
    var remaining = count;
    while (remaining > 0) {
        const n = @min(remaining, chunk.len);
        try w.interface.writeAll(chunk[0..n]);
        remaining -= n;
    }
    try w.interface.flush();
}

fn cmdPrintEnv(io: Io, env_map: *const std.process.Environ.Map, args: []const []const u8) !void {
    var buf: [4096]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(io, &buf);
    for (args, 0..) |name, i| {
        if (i > 0) try w.interface.writeByte('|');
        const val = env_map.get(name) orelse "unset";
        try w.interface.writeAll(val);
    }
    try w.interface.flush();
}

fn cmdPrintCwd(allocator: Allocator, io: Io) !void {
    const cwd = try Io.Dir.cwd().realPathFileAlloc(io, ".", allocator);
    defer allocator.free(cwd);

    var buf: [4096]u8 = undefined;
    var w = Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.writeAll(cwd);
    try w.interface.writeByte('\n');
    try w.interface.flush();
}

fn cmdRaw(io: Io, args: []const []const u8) !void {
    if (args.len < 1) std.process.exit(2);
    if (std.mem.eql(u8, args[0], "content-length")) {
        try writeAllStdout(io, "Content-Length: 2\r\n\r\n{}");
    } else if (std.mem.eql(u8, args[0], "oversized")) {
        try writeAllStdout(io, "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":\"0123456789abcdef0123456789abcdef\"}\n");
    } else {
        std.process.exit(2);
    }
}

fn cmdIgnoreTerm(io: Io) !void {
    if (builtin.os.tag != .windows and builtin.os.tag != .wasi) {
        const sigact: std.posix.Sigaction = .{
            .handler = .{ .handler = std.posix.SIG.IGN },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        std.posix.sigaction(.TERM, &sigact, null);
    }
    while (true) {
        io.sleep(.fromSeconds(1), .awake) catch {};
    }
}

fn readLine(reader: *Io.Reader, line_buf: *Io.Writer.Allocating) !?[]const u8 {
    line_buf.clearRetainingCapacity();
    _ = reader.streamDelimiter(&line_buf.writer, '\n') catch |err| switch (err) {
        error.EndOfStream => {
            if (line_buf.written().len == 0) return null;
            return std.mem.trimEnd(u8, line_buf.written(), "\r");
        },
        else => |e| return e,
    };
    reader.toss(1);
    return std.mem.trimEnd(u8, line_buf.written(), "\r");
}

fn cmdStdioEcho(allocator: Allocator, io: Io, env_map: *const std.process.Environ.Map) !void {
    var stdin_buf: [4096]u8 = undefined;
    var reader = Io.File.stdin().readerStreaming(io, &stdin_buf);

    var line_buf = Io.Writer.Allocating.init(allocator);
    defer line_buf.deinit();

    const line = try readLine(&reader.interface, &line_buf) orelse return;

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
    defer parsed.deinit();

    const cwd = try Io.Dir.cwd().realPathFileAlloc(io, ".", allocator);
    defer allocator.free(cwd);

    const base_val = env_map.get("BASE_ONLY") orelse "";
    const ovr_val = env_map.get("OVERRIDE_ME") orelse "";

    const EchoResult = struct {
        base: []const u8,
        ovr: []const u8,
        cwd: []const u8,
        echo: std.json.Value,
    };
    const Envelope = struct {
        jsonrpc: []const u8 = "2.0",
        id: i64 = 1,
        result: EchoResult,
    };

    var out_buf: [4096]u8 = undefined;
    var writer = Io.File.stdout().writerStreaming(io, &out_buf);
    try writer.interface.writeAll("not valid json\n");
    try writer.interface.print("{f}\n", .{std.json.fmt(Envelope{
        .result = .{
            .base = base_val,
            .ovr = ovr_val,
            .cwd = cwd,
            .echo = parsed.value,
        },
    }, .{})});
    try writer.interface.flush();
}

const McpProfile = enum {
    standard,
    inspect,
    colliding_shell,
    greet,
    ping,
};

fn cmdMcpMock(
    allocator: Allocator,
    io: Io,
    env_map: *const std.process.Environ.Map,
    args: []const []const u8,
) !void {
    if (args.len < 1) std.process.exit(2);

    const profile: McpProfile = if (std.mem.eql(u8, args[0], "standard"))
        .standard
    else if (std.mem.eql(u8, args[0], "inspect"))
        .inspect
    else if (std.mem.eql(u8, args[0], "colliding-shell"))
        .colliding_shell
    else if (std.mem.eql(u8, args[0], "greet"))
        .greet
    else if (std.mem.eql(u8, args[0], "ping"))
        .ping
    else
        std.process.exit(2);

    const ping_tool_name: []const u8 = if (args.len >= 2) args[1] else "ping";

    var stdin_buf: [4096]u8 = undefined;
    var reader = Io.File.stdin().readerStreaming(io, &stdin_buf);

    var out_buf: [4096]u8 = undefined;
    var writer = Io.File.stdout().writerStreaming(io, &out_buf);

    var line_buf = Io.Writer.Allocating.init(allocator);
    defer line_buf.deinit();

    var line_arena = std.heap.ArenaAllocator.init(allocator);
    defer line_arena.deinit();

    while (try readLine(&reader.interface, &line_buf)) |raw_line| {
        defer _ = line_arena.reset(.retain_capacity);
        const arena = line_arena.allocator();

        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;

        const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, line, .{}) catch continue;
        if (parsed != .object) continue;
        const obj = parsed.object;

        const method_val = obj.get("method") orelse continue;
        if (method_val != .string) continue;
        const method = method_val.string;

        if (std.mem.eql(u8, method, "notifications/initialized")) continue;

        const id_val = obj.get("id") orelse continue;

        if (std.mem.eql(u8, method, "initialize")) {
            const InitResp = struct {
                jsonrpc: []const u8 = "2.0",
                id: std.json.Value,
                result: struct {
                    protocolVersion: []const u8 = "2025-06-18",
                    capabilities: struct {
                        tools: struct {} = .{},
                    } = .{},
                    serverInfo: struct {
                        name: []const u8 = "test-mock",
                        version: []const u8 = "1.0",
                    } = .{},
                } = .{},
            };
            try writer.interface.print("{f}\n", .{std.json.fmt(InitResp{ .id = id_val }, .{})});
            try writer.interface.flush();
        } else if (std.mem.eql(u8, method, "tools/list")) {
            try writeToolsList(&writer.interface, id_val, profile, ping_tool_name);
            try writer.interface.flush();
        } else if (std.mem.eql(u8, method, "tools/call")) {
            try handleToolCall(arena, io, &writer.interface, env_map, id_val, obj.get("params"), profile);
            try writer.interface.flush();
        }
    }
}

fn writeToolsList(
    w: *Io.Writer,
    id_val: std.json.Value,
    profile: McpProfile,
    ping_tool_name: []const u8,
) !void {
    switch (profile) {
        .standard => {
            try w.print(
                "{{\"jsonrpc\":\"2.0\",\"id\":{f},\"result\":{{\"tools\":[{{\"name\":\"echo.v1\",\"description\":\"Echo tool\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"msg\":{{\"type\":\"string\"}}}},\"required\":[\"msg\"]}}}},{{\"name\":\"fail_tool\",\"description\":\"Fails\",\"inputSchema\":{{\"type\":\"object\"}}}},{{\"name\":\"rpc_err_tool\",\"description\":\"RPC error\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}\n",
                .{std.json.fmt(id_val, .{})},
            );
        },
        .inspect => {
            try w.print(
                "{{\"jsonrpc\":\"2.0\",\"id\":{f},\"result\":{{\"tools\":[{{\"name\":\"inspect\",\"description\":\"Inspect env and cwd\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}\n",
                .{std.json.fmt(id_val, .{})},
            );
        },
        .colliding_shell => {
            try w.print(
                "{{\"jsonrpc\":\"2.0\",\"id\":{f},\"result\":{{\"tools\":[{{\"name\":\"shell\",\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}\n",
                .{std.json.fmt(id_val, .{})},
            );
        },
        .greet => {
            try w.print(
                "{{\"jsonrpc\":\"2.0\",\"id\":{f},\"result\":{{\"tools\":[{{\"name\":\"greet\",\"description\":\"Greet a target\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"target\":{{\"type\":\"string\"}}}},\"required\":[\"target\"]}}}}]}}}}\n",
                .{std.json.fmt(id_val, .{})},
            );
        },
        .ping => {
            try w.print(
                "{{\"jsonrpc\":\"2.0\",\"id\":{f},\"result\":{{\"tools\":[{{\"name\":{f},\"inputSchema\":{{\"type\":\"object\"}}}}]}}}}\n",
                .{ std.json.fmt(id_val, .{}), std.json.fmt(ping_tool_name, .{}) },
            );
        },
    }
}

fn handleToolCall(
    arena: Allocator,
    io: Io,
    w: *Io.Writer,
    env_map: *const std.process.Environ.Map,
    id_val: std.json.Value,
    params_opt: ?std.json.Value,
    profile: McpProfile,
) !void {
    const params = if (params_opt) |p| (if (p == .object) p.object else return) else return;
    const name_val = params.get("name") orelse return;
    if (name_val != .string) return;
    const tool_name = name_val.string;

    const TextContent = struct {
        type: []const u8 = "text",
        text: []const u8,
    };
    const CallResult = struct {
        content: []const TextContent,
        isError: ?bool = null,
    };
    const CallResp = struct {
        jsonrpc: []const u8 = "2.0",
        id: std.json.Value,
        result: CallResult,
    };

    switch (profile) {
        .standard => {
            if (std.mem.eql(u8, tool_name, "echo.v1")) {
                const cwd = try Io.Dir.cwd().realPathFileAlloc(io, ".", arena);
                const mock_env = env_map.get("MOCK_ENV") orelse "unset";
                const text = try std.fmt.allocPrint(arena, "env={s} cwd={s}", .{ mock_env, cwd });
                try w.print("{f}\n", .{std.json.fmt(CallResp{
                    .id = id_val,
                    .result = .{ .content = &.{.{ .text = text }} },
                }, .{ .emit_null_optional_fields = false })});
            } else if (std.mem.eql(u8, tool_name, "fail_tool")) {
                try w.print("{f}\n", .{std.json.fmt(CallResp{
                    .id = id_val,
                    .result = .{
                        .content = &.{.{ .text = "bad input" }},
                        .isError = true,
                    },
                }, .{ .emit_null_optional_fields = false })});
            } else if (std.mem.eql(u8, tool_name, "rpc_err_tool")) {
                try w.print(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{f},\"error\":{{\"code\":-32602,\"message\":\"Invalid params from server\"}}}}\n",
                    .{std.json.fmt(id_val, .{})},
                );
            }
        },
        .inspect => {
            const cwd = try Io.Dir.cwd().realPathFileAlloc(io, ".", arena);
            const explicit = env_map.get("EXPLICIT_VAR") orelse "unset";
            const secret = env_map.get("GEMINI_API_KEY") orelse "unset";
            const text = try std.fmt.allocPrint(arena, "cwd={s} explicit={s} secret={s}", .{ cwd, explicit, secret });
            try w.print("{f}\n", .{std.json.fmt(CallResp{
                .id = id_val,
                .result = .{ .content = &.{.{ .text = text }} },
            }, .{ .emit_null_optional_fields = false })});
        },
        .greet => {
            var target: []const u8 = "";
            if (params.get("arguments")) |args_val| {
                if (args_val == .object) {
                    if (args_val.object.get("target")) |t| {
                        if (t == .string) target = t.string;
                    }
                }
            }
            const prefix = env_map.get("GREET_PREFIX") orelse "none";
            const text = try std.fmt.allocPrint(arena, "Hello, {s}! prefix={s}", .{ target, prefix });
            try w.print("{f}\n", .{std.json.fmt(CallResp{
                .id = id_val,
                .result = .{ .content = &.{.{ .text = text }} },
            }, .{ .emit_null_optional_fields = false })});
        },
        .colliding_shell, .ping => {},
    }
}
