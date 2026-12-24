const std = @import("std");
const provider = @import("provider");
const llm = @import("llm");
const agent = @import("agent");
const Session = agent.Session;
const Tool = agent.Tool;
const types = agent.types;
const acp_pkg = @import("acp");

const coma = @import("coma");
const cli = @import("cli.zig");
const MarkdownRendering = @import("MarkdownRendering.zig");

fn writeStdoutAll(io: std.Io, text: []const u8) !void {
    var stdout_buffer: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buffer);
    try stdout_writer.interface.writeAll(text);
    try stdout_writer.interface.flush();
}

/// Main CLI entry point for COMA.
pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const cli_args = if (args.len > 1) args[1..] else &.{};

    var dotenv = cli.DotEnv.loadFromDir(allocator, io, .cwd(), ".env") catch |err| {
        std.debug.print("Error reading .env file: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    defer dotenv.deinit();

    var outcome = try cli.loadConfig(allocator, io, cli_args, init.environ_map, &dotenv);
    defer outcome.deinit();

    const cfg = switch (outcome) {
        .ok => |*c| c,
        .err => |e| {
            std.debug.print("Error: {s}\n", .{e.message});
            std.process.exit(1);
        },
    };

    switch (cfg.mode) {
        .help => {
            try writeStdoutAll(io, cli.help_text);
            return;
        },
        .version => {
            var buf: [64]u8 = undefined;
            const line = try std.fmt.bufPrint(&buf, "coma {s}\n", .{coma.version});
            try writeStdoutAll(io, line);
            return;
        },
        .list_models, .chat, .acp => {},
    }

    var http_client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer http_client.deinit();

    var gemini_client: provider.Gemini = try .init(allocator, &http_client, cfg.api_key.?);
    const client = gemini_client.provider();
    defer client.deinit();

    if (cfg.mode == .list_models) {
        var models_arena = std.heap.ArenaAllocator.init(allocator);
        defer models_arena.deinit();

        const models_list = client.listModels(models_arena.allocator()) catch |err| {
            std.debug.print("Error: Failed to list models from provider: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        var stdout_buffer: [4096]u8 = undefined;
        var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buffer);
        for (models_list.models) |model| {
            try stdout_writer.interface.print("{s}\t{s}\n", .{ model.id, model.display_name });
        }
        try stdout_writer.interface.flush();
        return;
    }

    const selected_model: llm.types.Model = blk: {
        var models_arena = std.heap.ArenaAllocator.init(allocator);
        defer models_arena.deinit();

        const models_list = client.listModels(models_arena.allocator()) catch |err| {
            std.debug.print("Error: Failed to fetch available models from provider: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };

        break :blk (try cli.resolveModel(allocator, models_list.models, cfg.model.?)) orelse {
            std.debug.print(
                "Error: Model '{s}' not found. Run with --list-models to see available models.\n",
                .{cfg.model.?},
            );
            std.process.exit(1);
        };
    };
    defer {
        allocator.free(selected_model.id);
        allocator.free(selected_model.display_name);
    }

    var tools_buf: [2]*const Tool = undefined;
    const tools = cfg.collectTools(&tools_buf);

    const session_config: types.SessionConfig = .{
        .model = selected_model,
        .tools = tools,
        .mcp_options = .{ .http_client = &http_client },
        .system_prompt = cfg.system_prompt,
        .system_environment = .{ .environ_map = init.environ_map },
    };

    if (cfg.mode == .acp) {
        var stdin_buffer: [1024]u8 = undefined;
        var stdin_reader = std.Io.File.stdin().reader(io, &stdin_buffer);
        var stdout_buffer: [1024]u8 = undefined;
        var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buffer);

        const acp_config = acp_pkg.Server.Config{
            .provider = client,
            .default_session_config = session_config,
        };
        var server = acp_pkg.Server.init(allocator, io, &stdin_reader.interface, &stdout_writer.interface);
        defer server.deinit();

        std.debug.print("ACP Server (COMA v{s}): starting standard input/output loop...\n", .{coma.version});
        try server.run(acp_config);
        return;
    }

    var session: Session = try .init(allocator, io, client, session_config);
    defer session.deinit();

    std.debug.print(
        \\{s}============================================================================
        \\                       COMA v{s} — Interactive Chat
        \\============================================================================
        \\Model: {s} ({s})
        \\Type a prompt and press Enter.
        \\Type /help for commands, or /exit (or Ctrl+D) to quit.
        \\============================================================================{s}
        \\
    , .{
        MarkdownRendering.color_cyan,
        coma.version,
        selected_model.display_name,
        selected_model.id,
        MarkdownRendering.color_reset,
    });

    var stdin_buffer: [1024]u8 = undefined;
    var stdin_reader = std.Io.File.stdin().reader(io, &stdin_buffer);

    var turn_arena = std.heap.ArenaAllocator.init(allocator);
    defer turn_arena.deinit();

    while (true) {
        defer _ = turn_arena.reset(.retain_capacity);

        std.debug.print("\n{s}User > {s}", .{ MarkdownRendering.color_green ++ MarkdownRendering.color_bold, MarkdownRendering.color_reset });
        const raw_input = (cli.readLine(turn_arena.allocator(), &stdin_reader.interface, cli.max_repl_input_bytes) catch |err| switch (err) {
            error.LineTooLong => {
                std.debug.print("Error: Input exceeds maximum length ({d} bytes).\n", .{cli.max_repl_input_bytes});
                continue;
            },
            else => |e| return e,
        }) orelse break;
        const user_input = std.mem.trim(u8, raw_input, " \t\r\n");
        if (user_input.len == 0) continue;

        switch (cli.parseSlashCommand(user_input)) {
            .help => {
                std.debug.print("{s}", .{cli.repl_help_text});
                continue;
            },
            .exit => break,
            .unknown => |cmd| {
                std.debug.print("Unknown command '{s}'. Type /help for available commands.\n", .{cmd});
                continue;
            },
            .none => {},
        }

        const turn = types.Turn{ .prompt = user_input };
        var stream_ctx = MarkdownRendering.StreamContext{ .allocator = allocator };
        _ = session.executeTurnStreaming(turn_arena.allocator(), turn, MarkdownRendering.streamCallback, &stream_ctx) catch |err| {
            std.debug.print("Error during execution: {}\n", .{err});
            continue;
        };

        if (stream_ctx.current_type != null) {
            std.debug.print("\n", .{});
        }
    }
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(cli);
}
