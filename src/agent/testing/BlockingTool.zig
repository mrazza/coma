//! A test tool implementation that blocks until `should_stop` is set to true
//! or the underlying I/O context is canceled.

const std = @import("std");
const Io = std.Io;
const llm = @import("llm");
const Tool = @import("../Tool.zig");

const BlockingTool = @This();

/// Full descriptor for the blocking test tool.
pub const descriptor: llm.types.Tool = .{
    .name = "blocking_tool",
    .description = "A test tool that blocks until signaled to stop",
    .parameters = &.{},
};

const vtable: Tool.VTable = .{
    .execute = Tool.wrapExecute(descriptor, execute),
};

pub const State = struct {
    started_event: Io.Event = .unset,
    stop_event: Io.Event = .unset,

    pub fn isStarted(self: *const State) bool {
        return self.started_event.isSet();
    }

    pub fn waitUntilStarted(self: *State, io: Io) void {
        self.started_event.waitUncancelable(io);
    }

    pub fn stop(self: *State, io: Io) void {
        self.stop_event.set(io);
    }
};

tool: Tool,
state: *State,
io: Io,

pub fn init(state: *State, io: Io) BlockingTool {
    return .{
        .tool = .{
            .descriptor = descriptor,
            .vtable = &vtable,
        },
        .state = state,
        .io = io,
    };
}

/// Execution function using @fieldParentPtr.
pub fn execute(tool_ptr: *const Tool, alloc: std.mem.Allocator) Tool.CallError![]const u8 {
    const self: *const BlockingTool = @fieldParentPtr("tool", tool_ptr);
    self.state.started_event.set(self.io);
    try self.state.stop_event.wait(self.io);
    return try alloc.dupe(u8, "blocking tool done");
}

/// Returns true if the tool execution function has been entered.
pub fn isStarted(self: *const BlockingTool) bool {
    return self.state.isStarted();
}

/// Blocks until the tool execution function is entered.
pub fn waitUntilStarted(self: *const BlockingTool) void {
    self.state.waitUntilStarted(self.io);
}

/// Signals the tool execution to stop blocking and exit.
pub fn stop(self: *const BlockingTool) void {
    self.state.stop(self.io);
}
