//! Agent tool for executing shell commands.

const std = @import("std");
const builtin = @import("builtin");
const common = @import("common");
const TempFileTracker = common.TempFileTracker;
const agent = @import("../root.zig");
const SessionState = @import("../SessionState.zig");

pub const MAX_STREAM_LINES: usize = 2000;
pub const MAX_STREAM_BYTES: usize = 64 * 1024; // 64 KiB display limit per stream
pub const MAX_PROCESS_STREAM_BYTES: usize = 10 * 1024 * 1024; // 10 MiB limit per process stream
pub const DEFAULT_TIMEOUT_SECS: i64 = 30;

/// Structured result of a shell execution.
const ShellResult = struct {
    stdout: []const u8,
    stderr: []const u8,
    exit_code: ?u32 = null,
    error_message: ?[]const u8 = null,
};

/// Constructs an argv builder function for POSIX shells (`<shell_binary> -c <command>`).
pub fn makePosixArgv(comptime shell_binary: []const u8) fn (std.mem.Allocator, []const u8) std.mem.Allocator.Error![]const []const u8 {
    return struct {
        fn make(allocator: std.mem.Allocator, command: []const u8) std.mem.Allocator.Error![]const []const u8 {
            const argv = try allocator.alloc([]const u8, 3);
            argv[0] = shell_binary;
            argv[1] = "-c";
            argv[2] = command;
            return argv;
        }
    }.make;
}

/// Constructs an argv builder function for Windows Command Prompt (`cmd.exe /c <command>`).
pub fn makeCmdArgv(allocator: std.mem.Allocator, command: []const u8) std.mem.Allocator.Error![]const []const u8 {
    const argv = try allocator.alloc([]const u8, 3);
    argv[0] = "cmd.exe";
    argv[1] = "/c";
    argv[2] = command;
    return argv;
}

/// Constructs an argv builder function for PowerShell (`<pwsh_binary> -NoProfile -NonInteractive -Command <command>`).
pub fn makePowershellArgv(comptime pwsh_binary: []const u8) fn (std.mem.Allocator, []const u8) std.mem.Allocator.Error![]const []const u8 {
    return struct {
        fn make(allocator: std.mem.Allocator, command: []const u8) std.mem.Allocator.Error![]const []const u8 {
            const argv = try allocator.alloc([]const u8, 5);
            argv[0] = pwsh_binary;
            argv[1] = "-NoProfile";
            argv[2] = "-NonInteractive";
            argv[3] = "-Command";
            argv[4] = command;
            return argv;
        }
    }.make;
}

/// Executes a command with the specified argv and timeout duration within the session context.
fn executeCommandWithTimeout(
    allocator: std.mem.Allocator,
    io: std.Io,
    ctx: agent.ToolCallContext,
    argv: []const []const u8,
    duration: std.Io.Duration,
    timeout_display: []const u8,
) (std.mem.Allocator.Error || std.Io.Cancelable)![]const u8 {
    const sys_env = ctx.getSystemEnvironment();
    const cwd: std.process.Child.Cwd = if (sys_env.cwd) |dir| .{ .path = dir } else .inherit;

    const timeout: std.Io.Timeout = (std.Io.Timeout{ .duration = .{ .raw = duration, .clock = .awake } }).toDeadline(io);

    const run_res = std.process.run(allocator, io, .{
        .argv = argv,
        .cwd = cwd,
        .environ_map = sys_env.environ_map,
        .timeout = timeout,
        .stdout_limit = std.Io.Limit.limited(MAX_PROCESS_STREAM_BYTES),
        .stderr_limit = std.Io.Limit.limited(MAX_PROCESS_STREAM_BYTES),
    });

    if (run_res) |res| {
        defer {
            allocator.free(res.stdout);
            allocator.free(res.stderr);
        }

        const processed_stdout = try processStream(allocator, io, ctx, .stdout, res.stdout);
        defer allocator.free(processed_stdout);

        const processed_stderr = try processStream(allocator, io, ctx, .stderr, res.stderr);
        defer allocator.free(processed_stderr);

        const exit_code: ?u32 = switch (res.term) {
            .exited => |code| code,
            else => null,
        };

        const term_error_msg: ?[]const u8 = switch (res.term) {
            .exited => null,
            .signal => |sig| try std.fmt.allocPrint(allocator, "Process terminated by signal {d}", .{@backingInt(sig)}),
            .stopped => |sig| try std.fmt.allocPrint(allocator, "Process stopped by signal {d}", .{sig}),
            .unknown => |val| try std.fmt.allocPrint(allocator, "Process terminated abnormally (status {d})", .{val}),
        };
        defer if (term_error_msg) |msg| allocator.free(msg);

        const shell_res: ShellResult = .{
            .stdout = processed_stdout,
            .stderr = processed_stderr,
            .exit_code = exit_code,
            .error_message = term_error_msg,
        };

        return try common.json.stringifyAlloc(allocator, shell_res, .{});
    } else |err| {
        const error_msg = switch (err) {
            error.OutOfMemory, error.Canceled => |e| return e,
            error.Timeout => try std.fmt.allocPrint(allocator, "Command timed out after {s}", .{timeout_display}),
            error.StreamTooLong => try std.fmt.allocPrint(allocator, "Command output exceeded maximum process stream limit ({d} bytes)", .{MAX_PROCESS_STREAM_BYTES}),
            else => try std.fmt.allocPrint(allocator, "Failed to execute command: {}", .{err}),
        };
        defer allocator.free(error_msg);

        const shell_res: ShellResult = .{
            .stdout = "",
            .stderr = "",
            .exit_code = null,
            .error_message = error_msg,
        };

        return try common.json.stringifyAlloc(allocator, shell_res, .{});
    }
}

/// Creates an agent `Tool` configured for the specified shell name and argv builder function.
pub fn makeTool(
    comptime shell_name: []const u8,
    comptime make_argv_fn: fn (allocator: std.mem.Allocator, command: []const u8) std.mem.Allocator.Error![]const []const u8,
) agent.Tool {
    const description = std.fmt.comptimePrint(
        \\Execute a shell command in the session's working directory.
        \\Commands run under `{s}` - write command strings in that shell's syntax.
        \\Execution is non-interactive; stdin is ignored.
        \\Returns an object with stdout and stderr as separate fields.
        \\The output of each stream is limited to up to {d} lines ({d} KiB); longer outputs will be saved to a temporary file.
    , .{ shell_name, MAX_STREAM_LINES, MAX_STREAM_BYTES / 1024 });

    const S = struct {
        fn execute(allocator: std.mem.Allocator, io: std.Io, ctx: agent.ToolCallContext, command: []const u8, timeout_secs: ?i64) (std.mem.Allocator.Error || std.Io.Cancelable)![]const u8 {
            const argv = try make_argv_fn(allocator, command);
            defer allocator.free(argv);

            const effective_timeout_secs: i64 = if (timeout_secs) |t| (if (t > 0) t else DEFAULT_TIMEOUT_SECS) else DEFAULT_TIMEOUT_SECS;
            const dur: std.Io.Duration = .fromSeconds(effective_timeout_secs);
            var buf: [32]u8 = undefined;
            const timeout_display = std.fmt.bufPrint(&buf, "{d} seconds", .{effective_timeout_secs}) catch "30 seconds";
            return executeCommandWithTimeout(allocator, io, ctx, argv, dur, timeout_display);
        }
    };

    return agent.Tool.fromFn(.{
        .name = "shell",
        .description = description,
        .parameters = &.{
            .{
                .name = "command",
                .description = "The shell command to execute.",
                .type = .string,
                .required = true,
            },
            .{
                .name = "timeout_secs",
                .description = std.fmt.comptimePrint(
                    "The number of seconds to wait for the command to complete before terminating. If omitted, defaults to {d} seconds.",
                    .{DEFAULT_TIMEOUT_SECS},
                ),
                .type = .integer,
                .required = false,
            },
        },
    }, S.execute);
}

/// Pre-configured shell tools.
pub const sh = makeTool("sh", makePosixArgv("sh"));
pub const bash = makeTool("bash", makePosixArgv("bash"));
pub const zsh = makeTool("zsh", makePosixArgv("zsh"));
pub const cmd = makeTool("cmd", makeCmdArgv);
pub const powershell = makeTool("powershell", makePowershellArgv("powershell.exe"));
pub const pwsh = makeTool("pwsh", makePowershellArgv("pwsh"));

/// Default shell tool based on the host operating system.
pub const default = if (builtin.os.tag == .windows) cmd else sh;

const StreamKind = enum {
    stdout,
    stderr,

    fn tempFilePrefix(self: StreamKind) []const u8 {
        return switch (self) {
            .stdout => "coma_shell_stdout",
            .stderr => "coma_shell_stderr",
        };
    }
};

const CutoffReason = enum { lines, bytes };
const CutoffResult = struct {
    cutoff: usize,
    reason: CutoffReason,
};

fn processStream(allocator: std.mem.Allocator, io: std.Io, ctx: agent.ToolCallContext, stream: StreamKind, content: []const u8) (std.mem.Allocator.Error || std.Io.Cancelable)![]const u8 {
    const maybe_cutoff = findCutoff(content, MAX_STREAM_LINES, MAX_STREAM_BYTES);
    if (maybe_cutoff == null) {
        return try common.utf8.sanitize(allocator, content);
    }

    const cutoff_res = maybe_cutoff.?;
    const truncated_raw = content[0..cutoff_res.cutoff];
    const sanitized_truncated = try common.utf8.sanitize(allocator, truncated_raw);
    defer allocator.free(sanitized_truncated);

    const prefix = stream.tempFilePrefix();

    const reason_str = switch (cutoff_res.reason) {
        .lines => try std.fmt.allocPrint(allocator, "{d} lines", .{MAX_STREAM_LINES}),
        .bytes => try std.fmt.allocPrint(allocator, "{d} KiB", .{MAX_STREAM_BYTES / 1024}),
    };
    defer allocator.free(reason_str);

    const tracker = ctx.getOrInitState(TempFileTracker, TempFileTracker.initInPlace) catch return error.OutOfMemory;
    if (tracker.writeFile(io, ctx.getSystemEnvironment().temp_dir.?, prefix, content)) |temp_path| {
        return try std.fmt.allocPrint(
            allocator,
            "{s}\n\n[Output truncated to {s}. Full output saved to {s}]",
            .{ sanitized_truncated, reason_str, temp_path },
        );
    } else |err| switch (err) {
        error.OutOfMemory, error.Canceled => |e| return e,
        else => return try std.fmt.allocPrint(
            allocator,
            "{s}\n\n[Output truncated to {s}. Failed to save overflow file: {}]",
            .{ sanitized_truncated, reason_str, err },
        ),
    }
}

fn findCutoff(content: []const u8, max_lines: usize, max_bytes: usize) ?CutoffResult {
    var line_count: usize = 0;
    for (content, 0..) |byte, idx| {
        if (idx >= max_bytes) {
            var cut = max_bytes;
            while (cut > 0 and cut < content.len and (content[cut] & 0xC0) == 0x80) : (cut -= 1) {}
            return .{ .cutoff = cut, .reason = .bytes };
        }
        if (byte == '\n') {
            line_count += 1;
            if (line_count >= max_lines and idx + 1 < content.len) {
                return .{ .cutoff = idx + 1, .reason = .lines };
            }
        }
    }
    return null;
}

const llm = @import("llm");

fn extractTempFilePath(output: []const u8) ?[]const u8 {
    const prefix = "Full output saved to ";
    const idx = std.mem.indexOf(u8, output, prefix) orelse return null;
    const start = idx + prefix.len;
    const end_rel = std.mem.indexOf(u8, output[start..], "]") orelse return null;
    return output[start .. start + end_rel];
}

test "Shell tool descriptor metadata" {
    const tool = default;
    try std.testing.expectEqualStrings("shell", tool.descriptor.name);
    try std.testing.expect(std.mem.indexOf(u8, tool.descriptor.description, "2000 lines (64 KiB)") != null);
    try std.testing.expect(std.mem.indexOf(u8, tool.descriptor.description, "non-interactive") != null);
    try std.testing.expectEqual(2, tool.descriptor.parameters.len);
    try std.testing.expectEqualStrings("command", tool.descriptor.parameters[0].name);
    try std.testing.expectEqual(llm.types.Tool.Param.Type.string, tool.descriptor.parameters[0].type);
    try std.testing.expect(tool.descriptor.parameters[0].required);
    try std.testing.expectEqualStrings("timeout_secs", tool.descriptor.parameters[1].name);
    try std.testing.expectEqual(llm.types.Tool.Param.Type.integer, tool.descriptor.parameters[1].type);
    try std.testing.expect(!tool.descriptor.parameters[1].required);
    try std.testing.expect(std.mem.indexOf(u8, tool.descriptor.parameters[1].description, "defaults to 30 seconds") != null);
}

test "Shell tool default shell execution" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = default;
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "echo hello coma" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_default", args);

    try std.testing.expectEqualStrings("shell", result.tool_name);
    try std.testing.expectEqualStrings("call_default", result.id);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(0, parsed.value.exit_code.?);
    try std.testing.expectEqual(null, parsed.value.error_message);
    try std.testing.expect(std.mem.indexOf(u8, parsed.value.stdout, "hello coma") != null);
}

test "Shell tool stdout execution" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = sh;
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "echo hello coma" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_1", args);

    try std.testing.expectEqualStrings("shell", result.tool_name);
    try std.testing.expectEqualStrings("call_1", result.id);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(0, parsed.value.exit_code.?);
    try std.testing.expectEqual(null, parsed.value.error_message);
    try std.testing.expectEqualStrings("hello coma\n", parsed.value.stdout);
    try std.testing.expectEqualStrings("", parsed.value.stderr);
}

test "Shell tool stderr and non-zero exit code" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = sh;
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "echo error message >&2; exit 42" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_2", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(42, parsed.value.exit_code.?);
    try std.testing.expectEqual(null, parsed.value.error_message);
    try std.testing.expectEqualStrings("", parsed.value.stdout);
    try std.testing.expectEqualStrings("error message\n", parsed.value.stderr);
}

test "Shell tool timeout triggered" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = sh;
    // Run a sleep command that exceeds a small timeout
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "sleep 5" },
        },
        .{
            .name = "timeout_secs",
            .value = .{ .integer = 1 },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_3", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expect(parsed.value.error_message != null);
    try std.testing.expectEqualStrings("Command timed out after 1 seconds", parsed.value.error_message.?);
    try std.testing.expectEqual(null, parsed.value.exit_code);
}

test "Shell tool line cutoff and temp file overflow" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = sh;
    // Generate 2005 lines of output
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "i=1; while [ $i -le 2005 ]; do echo line $i; i=$((i+1)); done" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_4", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(0, parsed.value.exit_code.?);
    try std.testing.expect(std.mem.indexOf(u8, parsed.value.stdout, "[Output truncated to 2000 lines. Full output saved to ") != null);

    const temp_path = extractTempFilePath(parsed.value.stdout);
    try std.testing.expect(temp_path != null);
    try std.Io.Dir.accessAbsolute(io, temp_path.?, .{});
}

test "Shell tool missing required argument" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = default;
    const empty_args: []const llm.types.Argument = &.{};
    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    try std.testing.expectError(
        agent.Tool.CallError.RequiredArgumentMissing,
        tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_err", empty_args),
    );
}

test "Argv builders" {
    const allocator = std.testing.allocator;

    const posix_builder = makePosixArgv("custom_sh");
    const posix_argv = try posix_builder(allocator, "echo 1");
    defer allocator.free(posix_argv);
    try std.testing.expectEqual(3, posix_argv.len);
    try std.testing.expectEqualStrings("custom_sh", posix_argv[0]);
    try std.testing.expectEqualStrings("-c", posix_argv[1]);
    try std.testing.expectEqualStrings("echo 1", posix_argv[2]);

    const cmd_argv = try makeCmdArgv(allocator, "dir");
    defer allocator.free(cmd_argv);
    try std.testing.expectEqual(3, cmd_argv.len);
    try std.testing.expectEqualStrings("cmd.exe", cmd_argv[0]);
    try std.testing.expectEqualStrings("/c", cmd_argv[1]);
    try std.testing.expectEqualStrings("dir", cmd_argv[2]);

    const pwsh_builder = makePowershellArgv("pwsh");
    const pwsh_argv = try pwsh_builder(allocator, "Get-Process");
    defer allocator.free(pwsh_argv);
    try std.testing.expectEqual(5, pwsh_argv.len);
    try std.testing.expectEqualStrings("pwsh", pwsh_argv[0]);
    try std.testing.expectEqualStrings("-NoProfile", pwsh_argv[1]);
    try std.testing.expectEqualStrings("-NonInteractive", pwsh_argv[2]);
    try std.testing.expectEqualStrings("-Command", pwsh_argv[3]);
    try std.testing.expectEqualStrings("Get-Process", pwsh_argv[4]);
}

test "Custom makeTool" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const custom_tool = makeTool("sh", makePosixArgv("sh"));
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "printf 'custom tool output'" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try custom_tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_custom", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqualStrings("custom tool output", parsed.value.stdout);
    try std.testing.expectEqual(0, parsed.value.exit_code.?);
}

test "findCutoff helper" {
    const text_few_lines = "line 1\nline 2\nline 3\n";
    try std.testing.expectEqual(null, findCutoff(text_few_lines, 3, 100));
    try std.testing.expectEqual(null, findCutoff(text_few_lines, 5, 100));

    // Cutoff by lines
    const line_cutoff = findCutoff(text_few_lines, 2, 100);
    try std.testing.expect(line_cutoff != null);
    try std.testing.expectEqual(CutoffReason.lines, line_cutoff.?.reason);
    try std.testing.expectEqualStrings("line 1\nline 2\n", text_few_lines[0..line_cutoff.?.cutoff]);

    // Cutoff by bytes
    const byte_cutoff = findCutoff("abcdefghijklmnop", 10, 5);
    try std.testing.expect(byte_cutoff != null);
    try std.testing.expectEqual(CutoffReason.bytes, byte_cutoff.?.reason);
    try std.testing.expectEqualStrings("abcde", "abcdefghijklmnop"[0..byte_cutoff.?.cutoff]);

    // Cutoff does not split multi-byte UTF-8 sequence
    // '€' is 3 bytes: 0xE2 0x82 0xAC
    const utf8_text = "ab€cd"; // 2 + 3 + 2 = 7 bytes
    const cut_mid_char = findCutoff(utf8_text, 10, 4); // index 4 is in the middle of '€'
    try std.testing.expect(cut_mid_char != null);
    try std.testing.expectEqual(CutoffReason.bytes, cut_mid_char.?.reason);
    try std.testing.expectEqualStrings("ab", utf8_text[0..cut_mid_char.?.cutoff]);
}

test "Shell tool chatty command total timeout" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const dummy_tool = sh;
    const call_ctx: agent.ToolCallContext = .{
        .tool = &dummy_tool,
        .session_state = &session_state,
    };

    const command = "for i in 1 2 3 4 5 6 7 8 9 10; do echo $i; sleep 0.03; done";
    const argv = try makePosixArgv("sh")(testing_allocator, command);
    defer testing_allocator.free(argv);

    const result_json = try executeCommandWithTimeout(
        testing_allocator,
        io,
        call_ctx,
        argv,
        .fromMilliseconds(100),
        "100ms",
    );
    defer testing_allocator.free(result_json);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result_json, .{});
    defer parsed.deinit();

    try std.testing.expect(parsed.value.error_message != null);
    try std.testing.expectEqualStrings("Command timed out after 100ms", parsed.value.error_message.?);
    try std.testing.expectEqual(null, parsed.value.exit_code);
}

test "Shell tool single long line byte cap truncation" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = sh;
    // Generate a single 70 KiB string without newlines
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "printf '%*s' 70000 '' | tr ' ' 'a'" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_byte_cap", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(0, parsed.value.exit_code.?);
    try std.testing.expect(std.mem.indexOf(u8, parsed.value.stdout, "[Output truncated to 64 KiB. Full output saved to ") != null);

    const temp_path = extractTempFilePath(parsed.value.stdout);
    try std.testing.expect(temp_path != null);
    try std.Io.Dir.accessAbsolute(io, temp_path.?, .{});
}

test "Shell tool non-UTF8 output sanitization" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;
    var session_state = try SessionState.init(testing_allocator, io, .{});
    defer session_state.deinit();

    const tool = sh;
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "printf 'hello \\377\\376 world'" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_non_utf8", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(0, parsed.value.exit_code.?);
    try std.testing.expectEqualStrings("hello \u{FFFD}\u{FFFD} world", parsed.value.stdout);
}

test "overflow files created during tool execution are automatically deleted on session_state.deinit" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var temp_file_path: ?[]const u8 = null;
    defer if (temp_file_path) |p| testing_allocator.free(p);

    {
        var session_state = try SessionState.init(testing_allocator, io, .{});
        defer session_state.deinit();

        const tool = sh;
        const args: []const llm.types.Argument = &.{
            .{
                .name = "command",
                .value = .{ .string = "i=1; while [ $i -le 2005 ]; do echo line $i; i=$((i+1)); done" },
            },
        };

        var arena = std.heap.ArenaAllocator.init(testing_allocator);
        defer arena.deinit();
        const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_cleanup_test", args);

        const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
        defer parsed.deinit();

        try std.testing.expectEqual(0, parsed.value.exit_code.?);

        temp_file_path = try testing_allocator.dupe(u8, extractTempFilePath(parsed.value.stdout).?);

        // Verify the file exists on disk right now
        const file = try std.Io.Dir.openFileAbsolute(io, temp_file_path.?, .{ .mode = .read_only });
        file.close(io);
    }

    // session_state.deinit() has now run!
    // Verify that the file has been automatically removed from disk
    const open_res = std.Io.Dir.openFileAbsolute(io, temp_file_path.?, .{ .mode = .read_only });
    try std.testing.expectError(error.FileNotFound, open_res);
}

test "processStream overflow files are tracked and cleaned up on session_state.deinit" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var temp_path_stdout: ?[]const u8 = null;
    defer if (temp_path_stdout) |p| testing_allocator.free(p);
    var temp_path_stderr: ?[]const u8 = null;
    defer if (temp_path_stderr) |p| testing_allocator.free(p);

    {
        var session_state = try SessionState.init(testing_allocator, io, .{});
        defer session_state.deinit();

        const dummy_tool = sh;
        const call_ctx: agent.ToolCallContext = .{
            .tool = &dummy_tool,
            .session_state = &session_state,
        };

        const long_content: *const [4010]u8 = @ptrCast(&@as([2005][2]u8, @splat("a\n".*)));

        const out_res = try processStream(testing_allocator, io, call_ctx, .stdout, long_content);
        defer testing_allocator.free(out_res);

        const err_res = try processStream(testing_allocator, io, call_ctx, .stderr, long_content);
        defer testing_allocator.free(err_res);

        temp_path_stdout = try testing_allocator.dupe(u8, extractTempFilePath(out_res).?);
        temp_path_stderr = try testing_allocator.dupe(u8, extractTempFilePath(err_res).?);

        const f1 = try std.Io.Dir.openFileAbsolute(io, temp_path_stdout.?, .{ .mode = .read_only });
        f1.close(io);
        const f2 = try std.Io.Dir.openFileAbsolute(io, temp_path_stderr.?, .{ .mode = .read_only });
        f2.close(io);
    }

    try std.testing.expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(io, temp_path_stdout.?, .{ .mode = .read_only }));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(io, temp_path_stderr.?, .{ .mode = .read_only }));
}

test "processStream uses TMPDIR from session_state SystemEnvironment.environ_map and cleans up on deinit" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, testing_allocator);
    defer testing_allocator.free(tmp_path);

    var map = std.process.Environ.Map.init(testing_allocator);
    defer map.deinit();
    try map.put("TMPDIR", tmp_path);

    var temp_path: ?[]const u8 = null;
    defer if (temp_path) |p| testing_allocator.free(p);

    {
        var session_state = try SessionState.init(testing_allocator, io, .{ .environ_map = &map });
        defer session_state.deinit();

        const dummy_tool = sh;
        const call_ctx: agent.ToolCallContext = .{
            .tool = &dummy_tool,
            .session_state = &session_state,
        };

        const long_content: *const [4010]u8 = @ptrCast(&@as([2005][2]u8, @splat("a\n".*)));
        const out_res = try processStream(testing_allocator, io, call_ctx, .stdout, long_content);
        defer testing_allocator.free(out_res);

        temp_path = try testing_allocator.dupe(u8, extractTempFilePath(out_res).?);
        try std.testing.expect(std.mem.startsWith(u8, temp_path.?, tmp_path));
        try std.Io.Dir.accessAbsolute(io, temp_path.?, .{});
    }

    try std.testing.expectError(error.FileNotFound, std.Io.Dir.accessAbsolute(io, temp_path.?, .{}));
}

test "Shell tool passes session_state SystemEnvironment.environ_map to child process" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var map = std.process.Environ.Map.init(testing_allocator);
    defer map.deinit();
    try map.put("COMA_SESSION_TEST_VAR", "hello_session_env");

    var session_state = try SessionState.init(testing_allocator, io, .{ .environ_map = &map });
    defer session_state.deinit();

    const tool = sh;
    const args: []const llm.types.Argument = &.{
        .{ .name = "command", .value = .{ .string = "printf '%s' \"$COMA_SESSION_TEST_VAR\"" } },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_env_test", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(@as(?u32, 0), parsed.value.exit_code);
    try std.testing.expectEqualStrings("hello_session_env", parsed.value.stdout);
}

test "Shell tool environ_map replaces host environment instead of merging" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var map = std.process.Environ.Map.init(testing_allocator);
    defer map.deinit();
    try map.put("COMA_ONLY_VAR", "isolated");

    var session_state = try SessionState.init(testing_allocator, io, .{ .environ_map = &map });
    defer session_state.deinit();

    const tool = sh;
    const args: []const llm.types.Argument = &.{
        .{ .name = "command", .value = .{ .string = "printf '%s|%s' \"$COMA_ONLY_VAR\" \"${HOME:-unset}\"" } },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_env_replace", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(@as(?u32, 0), parsed.value.exit_code);
    try std.testing.expectEqualStrings("isolated|unset", parsed.value.stdout);
}

test "Shell tool executes inside session_state SystemEnvironment.cwd" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, testing_allocator);
    defer testing_allocator.free(tmp_path);

    var session_state = try SessionState.init(testing_allocator, io, .{
        .cwd = tmp_path,
    });
    defer session_state.deinit();

    const tool = default;
    const cmd_str = if (builtin.os.tag == .windows) "cd" else "pwd -P";
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = cmd_str },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_cwd_test", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(0, parsed.value.exit_code.?);
    const trimmed_stdout = std.mem.trim(u8, parsed.value.stdout, "\r\n ");
    try std.testing.expectEqualStrings(tmp_path, trimmed_stdout);
}

test "Shell tool with non-existent SystemEnvironment.cwd returns structured error" {
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_path = try tmp.parent_dir.realPathFileAlloc(io, &tmp.sub_path, testing_allocator);
    defer testing_allocator.free(tmp_path);

    const missing_cwd = try std.fs.path.join(testing_allocator, &.{ tmp_path, "does_not_exist" });
    defer testing_allocator.free(missing_cwd);

    var session_state = try SessionState.init(testing_allocator, io, .{
        .cwd = missing_cwd,
    });
    defer session_state.deinit();

    const tool = default;
    const args: []const llm.types.Argument = &.{
        .{
            .name = "command",
            .value = .{ .string = "echo should_not_run" },
        },
    };

    var arena = std.heap.ArenaAllocator.init(testing_allocator);
    defer arena.deinit();
    const result = try tool.execute(testing_allocator, arena.allocator(), io, &session_state, "call_missing_cwd", args);

    const parsed = try std.json.parseFromSlice(ShellResult, testing_allocator, result.result, .{});
    defer parsed.deinit();

    try std.testing.expectEqual(null, parsed.value.exit_code);
    try std.testing.expect(parsed.value.error_message != null);
    try std.testing.expect(std.mem.startsWith(u8, parsed.value.error_message.?, "Failed to execute command:"));
}

test "Concurrent processStream overflow tracking is thread-safe and cleaned up on session_state.deinit" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing_allocator = std.testing.allocator;
    const io = std.testing.io;

    var paths: [8]?[]const u8 = @splat(null);
    defer for (paths) |maybe_path| {
        if (maybe_path) |p| testing_allocator.free(p);
    };

    {
        var session_state = try SessionState.init(testing_allocator, io, .{});
        defer session_state.deinit();

        const dummy_tool = sh;
        const call_ctx: agent.ToolCallContext = .{
            .tool = &dummy_tool,
            .session_state = &session_state,
        };

        const long_content: *const [4010]u8 = @ptrCast(&@as([2005][2]u8, @splat("a\n".*)));

        const Worker = struct {
            fn run(
                alloc: std.mem.Allocator,
                worker_io: std.Io,
                ctx: agent.ToolCallContext,
                stream: StreamKind,
                content: []const u8,
                out_path: *?[]const u8,
            ) std.Io.Cancelable!void {
                const res = processStream(alloc, worker_io, ctx, stream, content) catch unreachable;
                defer alloc.free(res);
                out_path.* = alloc.dupe(u8, extractTempFilePath(res).?) catch unreachable;
            }
        };

        var group: std.Io.Group = .init;
        defer group.cancel(io);

        for (0..8) |i| {
            const stream: StreamKind = if (i % 2 == 0) .stdout else .stderr;
            group.async(io, Worker.run, .{ testing_allocator, io, call_ctx, stream, long_content, &paths[i] });
        }
        try group.await(io);

        for (paths) |maybe_path| {
            const p = maybe_path.?;
            const f = try std.Io.Dir.openFileAbsolute(io, p, .{ .mode = .read_only });
            f.close(io);
        }
    }

    for (paths) |maybe_path| {
        const p = maybe_path.?;
        try std.testing.expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(io, p, .{ .mode = .read_only }));
    }
}
