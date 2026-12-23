//! A mock implementation of the `llm.Provider` interface for testing.

const std = @import("std");
const Allocator = std.mem.Allocator;
const llm = @import("llm");
const Provider = llm.Provider;
const types = llm.types;

const ListModelsResult = types.ListModelsResult;
const StepResult = types.StepResult;
const StepContinuation = types.StepContinuation;
const SessionConfig = types.SessionConfig;
const Step = types.Step;
const StepOutcome = types.StepOutcome;

const MockProvider = @This();

interface: Provider = .{ .vtable = &vtable },

/// Optional allocator used to record `last_input_steps` independently of the caller's
/// step `arena`. When `null`, `last_input_steps` is not recorded.
allocator: ?Allocator = null,

/// Tracks the number of times `listModels` was called.
list_models_calls: usize = 0,
/// Tracks the number of times `executeStep` was called.
execute_step_calls: usize = 0,
/// Tracks the number of times `executeStepStreaming` was called.
execute_step_streaming_calls: usize = 0,
/// Tracks the number of times `deinit` was called.
deinit_calls: usize = 0,

/// Stores the arena allocator passed to the last method call.
last_arena: ?Allocator = null,
/// Stores the session configuration from the last `executeStep` call.
last_session_config: ?SessionConfig = null,
/// Stores the input steps from the last `executeStep` call (recorded only when `allocator != null`).
last_input_steps: ?[]const Step = null,
/// Stores the previous step from the last `executeStep` call.
last_previous_step: ?*const StepContinuation = null,

/// Optional fixed result to return from `listModels`.
list_models_result: ?(Provider.ProviderError!ListModelsResult) = null,
/// Optional sequence of results/outcomes to return from successive `executeStep` or `executeStepStreaming` calls.
execute_step_results: ?[]const (Provider.ProviderError!StepOutcome) = null,
/// Whether to loop back to the start of execute_step_results when more calls are made than outcomes available.
execute_step_results_loop: bool = true,
/// Optional sequence of streaming chunks to emit during successive `executeStepStreaming` calls.
execute_step_streaming_chunks: ?[]const []const types.StreamingChunk = null,

const vtable = Provider.VTable{
    .list_models = MockProvider.list_models,
    .execute_step = MockProvider.execute_step,
    .execute_step_streaming = MockProvider.execute_step_streaming,
    .deinit = MockProvider.deinitVtable,
};

/// Returns the generic `llm.Provider` interface for this mock instance.
pub fn provider(self: *MockProvider) *Provider {
    return &self.interface;
}

/// A dummy virtual table for `StepContinuation` used by the mock.
pub const mock_continuation_vtable = StepContinuation.VTable{
    .deinit = dummyDeinitStepContinuation,
};

var default_step_continuation: StepContinuation = .{
    .vtable = &mock_continuation_vtable,
};

fn dummyDeinitStepContinuation(self: *StepContinuation) void {
    _ = self;
}

/// Mock implementation of `listModels`.
fn list_models(prov: *Provider, arena: Allocator) Provider.ProviderError!ListModelsResult {
    const self: *MockProvider = @fieldParentPtr("interface", prov);
    self.list_models_calls += 1;
    self.last_arena = arena;
    if (self.list_models_result) |res| {
        return res;
    }
    return .{};
}

fn clearLastInputSteps(self: *MockProvider) void {
    if (self.last_input_steps) |steps| {
        if (self.allocator) |alloc| {
            for (steps) |step| {
                switch (step) {
                    .prompt => |p| alloc.free(p),
                    .tool_result => |tr| {
                        alloc.free(tr.tool_name);
                        alloc.free(tr.id);
                        alloc.free(tr.result);
                    },
                }
            }
            alloc.free(steps);
        }
        self.last_input_steps = null;
    }
}

fn dupeInputSteps(alloc: Allocator, input: []const Step) Allocator.Error![]const Step {
    var list: std.ArrayList(Step) = .empty;
    errdefer {
        for (list.items) |step| {
            switch (step) {
                .prompt => |p| alloc.free(p),
                .tool_result => |tr| {
                    alloc.free(tr.tool_name);
                    alloc.free(tr.id);
                    alloc.free(tr.result);
                },
            }
        }
        list.deinit(alloc);
    }
    for (input) |step| {
        switch (step) {
            .prompt => |p| {
                const p_copy = try alloc.dupe(u8, p);
                errdefer alloc.free(p_copy);
                try list.append(alloc, .{ .prompt = p_copy });
            },
            .tool_result => |tr| {
                const name_copy = try alloc.dupe(u8, tr.tool_name);
                errdefer alloc.free(name_copy);
                const id_copy = try alloc.dupe(u8, tr.id);
                errdefer alloc.free(id_copy);
                const res_copy = try alloc.dupe(u8, tr.result);
                errdefer alloc.free(res_copy);
                try list.append(alloc, .{ .tool_result = .{
                    .tool_name = name_copy,
                    .id = id_copy,
                    .result = res_copy,
                } });
            },
        }
    }
    return try list.toOwnedSlice(alloc);
}

fn recordInputSteps(self: *MockProvider, input: []const Step) void {
    self.clearLastInputSteps();
    const alloc = self.allocator orelse return;
    self.last_input_steps = dupeInputSteps(alloc, input) catch return;
}

/// Mock implementation of `executeStep`.
fn execute_step(
    prov: *Provider,
    arena: Allocator,
    session_config: SessionConfig,
    input: []const Step,
    previous_step: ?*const StepContinuation,
) Provider.ProviderError!StepOutcome {
    const self: *MockProvider = @fieldParentPtr("interface", prov);
    self.execute_step_calls += 1;
    self.last_arena = arena;
    self.last_session_config = session_config;
    self.recordInputSteps(input);
    self.last_previous_step = previous_step;
    if (self.execute_step_results) |results| {
        if (results.len == 0) {
            @panic("execute_step_results is empty");
        }
        const call_idx = self.execute_step_calls - 1;
        if (call_idx < results.len) {
            return results[call_idx];
        } else if (self.execute_step_results_loop) {
            return results[call_idx % results.len];
        } else {
            @panic("execute_step called more times than available outcomes");
        }
    }
    return StepOutcome{
        .result = .{},
        .continuation = &default_step_continuation,
    };
}

/// Mock implementation of `executeStepStreaming`.
fn execute_step_streaming(
    prov: *Provider,
    arena: Allocator,
    session_config: SessionConfig,
    input: []const Step,
    previous_step: ?*const StepContinuation,
    callback: types.StreamingCallback,
    callback_context: ?*anyopaque,
) Provider.ProviderError!StepOutcome {
    const self: *MockProvider = @fieldParentPtr("interface", prov);
    self.execute_step_streaming_calls += 1;
    self.last_arena = arena;
    self.last_session_config = session_config;
    self.recordInputSteps(input);
    self.last_previous_step = previous_step;
    if (self.execute_step_streaming_chunks) |chunks_list| {
        if (chunks_list.len > 0) {
            const call_idx = self.execute_step_streaming_calls - 1;
            const idx = if (self.execute_step_results_loop) call_idx % chunks_list.len else call_idx;
            if (idx < chunks_list.len) {
                for (chunks_list[idx]) |chunk| {
                    callback(callback_context, chunk);
                }
            } else {
                @panic("execute_step_streaming called more times than available streaming chunks");
            }
        }
    }
    if (self.execute_step_results) |results| {
        if (results.len == 0) {
            @panic("execute_step_results is empty");
        }
        const call_idx = self.execute_step_streaming_calls - 1;
        if (call_idx < results.len) {
            return results[call_idx];
        } else if (self.execute_step_results_loop) {
            return results[call_idx % results.len];
        } else {
            @panic("execute_step_streaming called more times than available outcomes");
        }
    }
    return StepOutcome{
        .result = .{},
        .continuation = &default_step_continuation,
    };
}

/// Mock implementation of `deinit`.
fn deinitVtable(prov: *Provider) void {
    const self: *MockProvider = @fieldParentPtr("interface", prov);
    self.deinit();
}

pub fn deinit(self: *MockProvider) void {
    self.deinit_calls += 1;
    self.clearLastInputSteps();
}

/// Helper constructor to create a mock `StepContinuation` with standard mock vtable.
pub fn stepContinuation() *StepContinuation {
    return &default_step_continuation;
}

test "MockProvider recordInputSteps cleans up cleanly on OOM" {
    const base_alloc = std.testing.allocator;
    const steps = [_]Step{
        .{ .prompt = "hello" },
        .{ .tool_result = .{ .tool_name = "shell", .id = "tc-1", .result = "output" } },
    };

    var fail_idx: usize = 0;
    while (true) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
        var mock = MockProvider{ .allocator = failing.allocator() };
        defer mock.deinit();

        mock.recordInputSteps(&steps);
        if (!failing.has_induced_failure) {
            try std.testing.expectEqual(@as(usize, 2), mock.last_input_steps.?.len);
            try std.testing.expectEqualStrings("output", mock.last_input_steps.?[1].tool_result.result);
            break;
        }
        try std.testing.expectEqual(@as(?[]const Step, null), mock.last_input_steps);
    }
}
