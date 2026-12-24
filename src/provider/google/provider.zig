const std = @import("std");
const common = @import("common");
const llm = @import("llm");
const api = @import("api.zig");
const makeUri = @import("uri.zig").makeUri;
const converter = @import("converter.zig");
const MakeJsonClient = @import("../json_client.zig").MakeJsonClient;
const gemini_types = @import("types.zig");
const accumulator = @import("accumulator.zig");

const Provider = llm.Provider;
const ProviderError = llm.Provider.ProviderError;
const Allocator = std.mem.Allocator;
const StepAccumulator = accumulator.StepAccumulator;
const TransientDelta = accumulator.TransientDelta;

pub const Gemini = MakeProvider(std.http.Client);

/// Generates a Gemini provider type parameterized by the underlying HTTP client type.
///
/// `ClientType` is the type of the HTTP client that will be used by the `rpc_client` (e.g. `std.http.Client` or a mock client).
/// Returns a type representing the provider instance.
fn MakeProvider(comptime ClientType: type) type {
    return struct {
        interface: Provider = .{ .vtable = &vtable },
        /// Memory allocator used for copying the API key and other internal allocations.
        allocator: Allocator,
        /// The JSON client wrapper used to handle low-level HTTP requests and responses.
        rpc_client: MakeJsonClient(ClientType),
        /// A copy of the API key used to authorize requests against the Gemini API.
        /// Owned by this provider and freed upon calling `deinit`.
        api_key: []const u8,

        const Self = @This();
        const vtable: Provider.VTable = .{
            .list_models = listModels,
            .execute_step = executeStep,
            .execute_step_streaming = executeStepStreaming,
            .deinit = deinitVtable,
        };

        /// Initializes a new instance of the Gemini provider.
        ///
        /// `allocator` is used for internal allocations during the providers lifetime.
        /// `http_client` is the underlying client used to execute requests.
        /// `api_key` is the authentication key. The key's content is duplicated internally and owned by the provider.
        ///
        /// The caller must ensure that they call `deinit` on the provider (or the returned `llm.Provider`)
        /// to clean up memory.
        ///
        /// Returns a new `Self` instance, or `error.OutOfMemory` if the initialization fails.
        pub fn init(allocator: Allocator, http_client: *ClientType, api_key: []const u8) !Self {
            return .{
                .allocator = allocator,
                .rpc_client = .{
                    .http_client = http_client,
                },
                .api_key = try allocator.dupe(u8, api_key),
            };
        }

        /// Returns the generic `llm.Provider` interface for this Gemini instance.
        pub fn provider(self: *Self) *Provider {
            return &self.interface;
        }

        /// Frees the resources associated with the provider, including the copied API key.
        pub fn deinit(self: *Self) void {
            self.allocator.free(self.api_key);
            self.* = undefined;
        }

        fn deinitVtable(prov: *Provider) void {
            const self: *Self = @fieldParentPtr("interface", prov);
            self.deinit();
        }

        /// Lists all available Gemini models from the remote API into `arena`.
        ///
        /// `prov` is a pointer to the `llm.Provider` interface.
        /// `arena` owns all retained slices in the returned `ListModelsResult`.
        /// Transient scratch allocations use `self.allocator` and are freed before returning.
        pub fn listModels(prov: *Provider, arena: Allocator) ProviderError!llm.types.ListModelsResult {
            const self: *Self = @fieldParentPtr("interface", prov);

            const str_uri = try makeUri(self.allocator, .{ .path = &.{"models"}, .api_key = self.api_key });
            defer self.allocator.free(str_uri);
            const uri = std.Uri.parse(str_uri) catch return ProviderError.BadUri;

            const response = self.rpc_client.getRequest(self.allocator, arena, api.ListModelsResponse, uri) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return ProviderError.HttpRequestFailed,
            };
            const models = try converter.toModels(arena, response.models);
            return .{ .models = models };
        }

        /// Helper to construct the API URI and Request Payload.
        ///
        /// `arena_allocator` is an allocator (typically backed by an arena) used to allocate memory for
        /// the constructed URI string, tools, and converted input step payloads.
        /// `session_config` holds the configuration for the active session, including the chosen model and tools.
        /// `input` holds the current steps/prompts/results.
        /// `previous_step` optionally references the previous step result to continue a multi-turn conversation.
        /// `stream` specifies if the request will request a streaming chunked response.
        ///
        /// All allocated content in the return value belongs to the passed `arena_allocator` and the caller is
        /// responsible for its lifetime.
        ///
        /// Returns the structured URI and `CreateInteractionRequest` payload.
        fn buildCreateInteractionRequest(
            self: *const Self,
            arena_allocator: Allocator,
            session_config: llm.types.SessionConfig,
            input: []const llm.types.Step,
            previous_step: ?*const llm.types.StepContinuation,
            stream: bool,
        ) !struct { uri: std.Uri, payload: api.CreateInteractionRequest } {
            const previous_gemini_step: ?*const gemini_types.StepContinuation = if (previous_step) |step| @fieldParentPtr("interface", step) else null;

            var tools: []const api.Tool = &.{};
            if (session_config.tools.len > 0) {
                const tools_buf = try arena_allocator.alloc(api.Tool, session_config.tools.len);
                for (session_config.tools, 0..) |tool, i| {
                    tools_buf[i] = try converter.toGoogleTool(arena_allocator, tool);
                }
                tools = tools_buf;
            }

            const str_uri = try makeUri(arena_allocator, .{ .path = &.{"interactions"}, .api_key = self.api_key });
            const uri = std.Uri.parse(str_uri) catch return ProviderError.BadUri;

            const google_input: []api.CreateInteractionRequest.Step = try arena_allocator.alloc(api.CreateInteractionRequest.Step, input.len);
            for (input, 0..) |step, i| {
                google_input[i] = try converter.toGoogleStep(arena_allocator, step);
            }

            const request_payload: api.CreateInteractionRequest = .{
                .model = session_config.model.id,
                .input = google_input,
                .tools = tools,
                .previous_interaction_id = if (previous_gemini_step) |step| step.interaction_id else null,
                .stream = stream,
                .system_instruction = session_config.system_prompt,
            };

            return .{ .uri = uri, .payload = request_payload };
        }

        /// Executes a single interaction step using the Gemini API, waiting for the full response.
        ///
        /// `prov` is a pointer to the `llm.Provider` interface.
        /// `arena` owns all retained slices and argument trees in `StepOutcome.result`.
        /// Transient request/HTTP buffers and `StepOutcome.continuation` are allocated on `self.allocator`.
        /// The caller **MUST** call `deinit()` on `StepOutcome.continuation`.
        pub fn executeStep(
            prov: *Provider,
            arena: Allocator,
            session_config: llm.types.SessionConfig,
            input: []const llm.types.Step,
            previous_step: ?*const llm.types.StepContinuation,
        ) ProviderError!llm.types.StepOutcome {
            const self: *Self = @fieldParentPtr("interface", prov);
            var req_arena = std.heap.ArenaAllocator.init(self.allocator);
            defer req_arena.deinit();

            const req_data = try self.buildCreateInteractionRequest(req_arena.allocator(), session_config, input, previous_step, false);
            const response = self.rpc_client.postRequest(self.allocator, arena, api.CreateInteractionRequest, api.Interaction, req_data.uri, req_data.payload) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return ProviderError.HttpRequestFailed,
            };

            const step_continuation = try gemini_types.StepContinuation.init(self.allocator, response.id);
            errdefer step_continuation.deinit();

            var model_output_list: std.ArrayList(llm.types.ModelOutput) = .empty;
            defer model_output_list.deinit(self.allocator);
            var thoughts_list: std.ArrayList(llm.types.Thought) = .empty;
            defer thoughts_list.deinit(self.allocator);
            var tool_calls_list: std.ArrayList(llm.types.ToolCall) = .empty;
            defer tool_calls_list.deinit(self.allocator);

            for (response.steps) |step| {
                switch (step) {
                    .model_output => |contents| {
                        for (contents) |content| {
                            if (content.text) |text| {
                                try model_output_list.append(self.allocator, .{ .text = text });
                            }
                        }
                    },
                    .thought => |thoughts| {
                        for (thoughts) |thought| {
                            if (thought.text) |text| {
                                try thoughts_list.append(self.allocator, .{ .text = text });
                            }
                        }
                    },
                    .function_call => |call| {
                        try tool_calls_list.append(self.allocator, .{
                            .id = call.id,
                            .name = call.name,
                            .arguments = call.arguments,
                        });
                    },
                }
            }

            const model_output = try arena.dupe(llm.types.ModelOutput, model_output_list.items);
            const thoughts = try arena.dupe(llm.types.Thought, thoughts_list.items);
            const tool_calls = try arena.dupe(llm.types.ToolCall, tool_calls_list.items);

            return .{
                .result = .{
                    .model_output = model_output,
                    .thoughts = thoughts,
                    .tool_calls = tool_calls,
                },
                .continuation = step_continuation,
            };
        }

        /// Executes a single interaction step using the Gemini API, streaming chunks of the response back.
        ///
        /// `prov` is a pointer to the `llm.Provider` interface.
        /// `arena` owns all retained slices and argument trees in the final `StepOutcome.result`.
        /// All transient request, HTTP, SSE parsing, and accumulation buffers use `self.allocator`
        /// and are freed before returning.
        ///
        /// **Memory Alert**:
        /// - The chunks sent to `callback` are managed by the Provider and will be freed after the callback returns.
        ///   The callback must copy/duplicate any data it needs to retain past the execution of the callback.
        /// - `StepOutcome.result` lives in `arena`; the caller **MUST** call `deinit()` on `StepOutcome.continuation`.
        pub fn executeStepStreaming(
            prov: *Provider,
            arena: Allocator,
            session_config: llm.types.SessionConfig,
            input: []const llm.types.Step,
            previous_step: ?*const llm.types.StepContinuation,
            callback: llm.types.StreamingCallback,
            callback_context: ?*anyopaque,
        ) ProviderError!llm.types.StepOutcome {
            const self: *Self = @fieldParentPtr("interface", prov);
            const scratch = self.allocator;

            var req_arena = std.heap.ArenaAllocator.init(scratch);
            defer req_arena.deinit();

            const req_data = try self.buildCreateInteractionRequest(req_arena.allocator(), session_config, input, previous_step, true);
            var streaming_response = self.rpc_client.postRequestStreaming(scratch, api.CreateInteractionRequest, req_data.uri, req_data.payload) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return ProviderError.HttpRequestFailed,
            };
            defer streaming_response.deinit();

            const reader = streaming_response.reader();
            var sse_reader = common.SseReader.init(scratch, reader);
            defer sse_reader.deinit();

            const Helper = struct {
                fn mapError(err: anyerror) ProviderError {
                    return switch (err) {
                        error.OutOfMemory => ProviderError.OutOfMemory,
                        else => ProviderError.BadResponse,
                    };
                }
            };

            var step_accumulators: std.ArrayList(StepAccumulator) = .empty;
            defer {
                for (step_accumulators.items) |*acc| {
                    acc.deinit(scratch);
                }
                step_accumulators.deinit(scratch);
            }
            var interaction_id: ?[]u8 = null;
            defer if (interaction_id) |id| scratch.free(id);

            while (true) {
                const sse_event = (sse_reader.nextEvent() catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ReadFailed, error.EventTooLarge => return ProviderError.BadResponse,
                }) orelse break;

                if (std.mem.eql(u8, sse_event.data, "[DONE]")) continue;

                const json_data = sse_event.data;

                var stream_event = std.json.parseFromSlice(
                    api.InteractionStreamEvent,
                    scratch,
                    json_data,
                    .{
                        .ignore_unknown_fields = true,
                        .allocate = .alloc_always,
                    },
                ) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    if (err == error.InvalidEnumTag) continue else return ProviderError.BadResponse;
                };
                defer stream_event.deinit();

                const event_type = stream_event.value;
                switch (event_type) {
                    .interaction_created => |e| {
                        if (interaction_id != null) return ProviderError.BadResponse;
                        interaction_id = try scratch.dupe(u8, e.interaction.id);
                        callback(callback_context, .{ .event = .{ .interaction_created = {} } });
                    },
                    .interaction_status_update => {
                        // Ignored.
                    },
                    .step_start => |e| {
                        if (step_accumulators.items.len <= e.index) {
                            try step_accumulators.appendNTimes(scratch, .empty, e.index + 1 - step_accumulators.items.len);
                        }
                        if (step_accumulators.items[e.index] != .empty) {
                            return ProviderError.BadResponse;
                        }

                        step_accumulators.items[e.index] = StepAccumulator.init(scratch, e.step) catch |err| return Helper.mapError(err);

                        const payload = converter.toStepStartPayload(e.step);
                        callback(callback_context, .{
                            .event = .{
                                .step_event = .{
                                    .index = e.index,
                                    .event = .{ .start = payload },
                                },
                            },
                        });
                        if (e.step == .function_call and e.step.function_call.arguments.len > 0) {
                            const fc = e.step.function_call;
                            callback(callback_context, .{
                                .event = .{
                                    .step_event = .{
                                        .index = e.index,
                                        .event = .{ .delta = converter.toToolCallDelta(fc.id, fc.name, fc.arguments) },
                                    },
                                },
                            });
                        }
                    },
                    .step_delta => |e| {
                        if (e.index >= step_accumulators.items.len) return ProviderError.BadResponse;
                        const acc: *StepAccumulator = &step_accumulators.items[e.index];
                        acc.appendStep(e.delta) catch |err| return Helper.mapError(err);

                        if (try acc.buildDelta(scratch, e.delta)) |delta_val| {
                            var t_delta = delta_val;
                            defer t_delta.deinit();
                            callback(callback_context, .{
                                .event = .{
                                    .step_event = .{
                                        .index = e.index,
                                        .event = .{ .delta = t_delta.delta },
                                    },
                                },
                            });
                        }
                    },
                    .step_stop => |e| {
                        callback(callback_context, .{
                            .event = .{
                                .step_event = .{
                                    .index = e.index,
                                    .event = .end,
                                },
                            },
                        });
                    },
                    .interaction_completed => |e| {
                        if (interaction_id == null or !std.mem.eql(u8, interaction_id.?, e.interaction.id)) return ProviderError.BadResponse;
                        callback(callback_context, .{ .event = .{ .interaction_completed = {} } });
                    },
                }
            }

            var final_model_outputs: std.ArrayList(llm.types.ModelOutput) = .empty;
            defer final_model_outputs.deinit(scratch);
            var final_thoughts: std.ArrayList(llm.types.Thought) = .empty;
            defer final_thoughts.deinit(scratch);
            var final_tool_calls: std.ArrayList(llm.types.ToolCall) = .empty;
            defer final_tool_calls.deinit(scratch);

            for (step_accumulators.items) |*acc| {
                switch (acc.*) {
                    .thought => |*list| {
                        try final_thoughts.append(scratch, .{
                            .text = try arena.dupe(u8, list.written()),
                        });
                    },
                    .model_output => |*list| {
                        try final_model_outputs.append(scratch, .{
                            .text = try arena.dupe(u8, list.written()),
                        });
                    },
                    .tool_call => |*tc| {
                        const parsed_args: []const llm.types.Argument = switch (tc.arguments) {
                            .streaming => |*buf| blk: {
                                const raw_args = std.mem.trim(u8, buf.written(), " \t\r\n");
                                if (raw_args.len == 0) break :blk &.{};
                                const json_parsed_args = std.json.parseFromSliceLeaky(
                                    std.json.Value,
                                    arena,
                                    raw_args,
                                    .{ .allocate = .alloc_always },
                                ) catch |err| {
                                    if (err == error.OutOfMemory) return error.OutOfMemory;
                                    return ProviderError.BadResponse;
                                };
                                break :blk api.parseArgumentsFromJsonObject(arena, json_parsed_args) catch |err| {
                                    if (err == error.OutOfMemory) return error.OutOfMemory;
                                    return ProviderError.BadResponse;
                                };
                            },
                            .parsed => |p| try llm.types.Argument.cloneSliceLeaky(arena, p.items),
                        };

                        try final_tool_calls.append(scratch, .{
                            .id = try arena.dupe(u8, tc.id),
                            .name = try arena.dupe(u8, tc.name),
                            .arguments = parsed_args,
                        });
                    },
                    .empty => {},
                }
            }

            const owned_outputs = try arena.dupe(llm.types.ModelOutput, final_model_outputs.items);
            const owned_thoughts = try arena.dupe(llm.types.Thought, final_thoughts.items);
            const owned_tool_calls = try arena.dupe(llm.types.ToolCall, final_tool_calls.items);

            const step_continuation = try gemini_types.StepContinuation.init(scratch, interaction_id orelse "unknown");

            return .{
                .result = .{
                    .model_output = owned_outputs,
                    .thoughts = owned_thoughts,
                    .tool_calls = owned_tool_calls,
                },
                .continuation = step_continuation,
            };
        }
    };
}

const testing = @import("testing");

test "Gemini initialization and deinitialization" {
    const allocator = std.testing.allocator;
    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{},
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    p.deinit();
}

test "Gemini.listModels success" {
    const allocator = std.testing.allocator;
    const response_json =
        \\{
        \\  "models": [
        \\    {
        \\      "name": "models/gemini-2.0-flash",
        \\      "version": "2.0",
        \\      "displayName": "Gemini 2.0 Flash",
        \\      "description": "Fast and versatile",
        \\      "inputTokenLimit": 1048576,
        \\      "outputTokenLimit": 8192
        \\    }
        \\  ]
        \\}
    ;

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/models",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .GET,
                .response_status = .ok,
                .response_body = response_json,
            },
        },
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const result = try p.listModels(arena.allocator());

    try std.testing.expectEqual(1, result.models.len);
    try std.testing.expectEqualStrings("models/gemini-2.0-flash", result.models[0].id);
    try std.testing.expectEqualStrings("Gemini 2.0 Flash", result.models[0].display_name);
}

test "Gemini.listModels HTTP failure" {
    const allocator = std.testing.allocator;

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/models",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .GET,
                .response_status = .internal_server_error,
                .response_body = "",
            },
        },
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    try std.testing.expectError(error.HttpRequestFailed, p.listModels(arena.allocator()));
}

test "Gemini.executeStep success" {
    const allocator = std.testing.allocator;

    const expected_payload = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":false}";
    const response_json =
        \\{
        \\  "id": "interaction_123",
        \\  "steps": [
        \\    {
        \\      "type": "thought",
        \\      "summary": [
        \\        {
        \\          "type": "text",
        \\          "text": "Thinking..."
        \\        }
        \\      ]
        \\    },
        \\    {
        \\      "type": "model_output",
        \\      "content": [
        \\        {
        \\          "type": "text",
        \\          "text": "Hello user!"
        \\        }
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    var call_counts = [_]usize{0};
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = expected_payload,
                .response_status = .ok,
                .response_body = response_json,
            },
        },
        .sequential = false,
        .call_counts = &call_counts,
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
    };
    const input = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStep(arena.allocator(), config, input, null);
    defer outcome.continuation.deinit();
    const result = outcome.result;
    const continuation = outcome.continuation;

    try std.testing.expectEqual(1, result.model_output.len);
    try std.testing.expectEqualStrings("Hello user!", result.model_output[0].text);
    try std.testing.expectEqual(1, result.thoughts.len);
    try std.testing.expectEqualStrings("Thinking...", result.thoughts[0].text);

    const gemini_continuation: *const gemini_types.StepContinuation = @fieldParentPtr("interface", continuation);
    try std.testing.expectEqualStrings("interaction_123", gemini_continuation.interaction_id);
    try std.testing.expectEqual(1, call_counts[0]);
}

test "Gemini.executeStep with previous step" {
    const allocator = std.testing.allocator;

    const payload1 = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":false}";
    const response1 =
        \\{
        \\  "id": "interaction_123",
        \\  "steps": [
        \\    {
        \\      "type": "model_output",
        \\      "content": [
        \\        {
        \\          "type": "text",
        \\          "text": "Hello user!"
        \\        }
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    const payload2 = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Next prompt\"}]}],\"previous_interaction_id\":\"interaction_123\",\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":false}";
    const response2 =
        \\{
        \\  "id": "interaction_456",
        \\  "steps": [
        \\    {
        \\      "type": "model_output",
        \\      "content": [
        \\        {
        \\          "type": "text",
        \\          "text": "Next response"
        \\        }
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    var call_counts = [_]usize{ 0, 0 };
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = payload1,
                .response_status = .ok,
                .response_body = response1,
            },
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = payload2,
                .response_status = .ok,
                .response_body = response2,
            },
        },
        .sequential = true,
        .call_counts = &call_counts,
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    // First call
    const input1 = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };
    const outcome1 = try p.executeStep(arena.allocator(), config, input1, null);
    defer outcome1.continuation.deinit();
    const result1 = outcome1.result;
    const continuation1 = outcome1.continuation;

    try std.testing.expectEqualStrings("Hello user!", result1.model_output[0].text);

    // Second call
    const input2 = &[_]llm.types.Step{
        .{ .prompt = "Next prompt" },
    };
    const outcome2 = try p.executeStep(arena.allocator(), config, input2, continuation1);
    defer outcome2.continuation.deinit();
    const result2 = outcome2.result;

    try std.testing.expectEqualStrings("Next response", result2.model_output[0].text);
    try std.testing.expectEqual(1, call_counts[0]);
    try std.testing.expectEqual(1, call_counts[1]);
}

test "Gemini.executeStep with tools" {
    const allocator = std.testing.allocator;

    const expected_payload = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\",\"description\":\"City\"}},\"required\":[\"location\"]}}],\"stream\":false}";
    const response_json =
        \\{
        \\  "id": "interaction_123",
        \\  "steps": [
        \\    {
        \\      "type": "model_output",
        \\      "content": [
        \\        {
        \\          "type": "text",
        \\          "text": "Weather is nice!"
        \\        }
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    var call_counts = [_]usize{0};
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = expected_payload,
                .response_status = .ok,
                .response_body = response_json,
            },
        },
        .sequential = false,
        .call_counts = &call_counts,
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const param = llm.types.Tool.Param{
        .name = "location",
        .description = "City",
        .type = .string,
        .required = true,
    };
    const tool = llm.types.Tool{
        .name = "get_weather",
        .description = "Get weather",
        .parameters = &.{param},
    };
    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
        .tools = &.{tool},
    };
    const input = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStep(arena.allocator(), config, input, null);
    defer outcome.continuation.deinit();
    const result = outcome.result;

    try std.testing.expectEqualStrings("Weather is nice!", result.model_output[0].text);
    try std.testing.expectEqual(1, call_counts[0]);
}

test "Gemini.executeStep HTTP failure" {
    const allocator = std.testing.allocator;

    var mock_client: testing.MockHttpClient = .{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .response_status = .internal_server_error,
                .response_body = "",
            },
        },
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
    };
    const input = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    try std.testing.expectError(error.HttpRequestFailed, p.executeStep(arena.allocator(), config, input, null));
}

test "Gemini.executeStepStreaming success" {
    const allocator = std.testing.allocator;

    const expected_payload = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}";
    const response_body =
        \\event: interaction.created
        \\data: {"event_type":"interaction.created","interaction":{"id":"interaction_streaming_123"}}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":0,"step":{"type":"thought"}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":0,"delta":{"type":"thought_summary","content":{"type":"text","text":"Thinking hard"}}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":0}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":1,"step":{"type":"model_output"}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":1,"delta":{"type":"text","text":"Hello from streaming!"}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":1}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":2,"step":{"type":"function_call","id":"call_999","name":"get_weather","arguments":{}}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":2,"delta":{"type":"arguments_delta","arguments":"{\"location\": \"San "}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":2,"delta":{"type":"arguments_delta","arguments":"Francisco\"}"}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":2}
        \\
        \\event: interaction.completed
        \\data: {"event_type":"interaction.completed","interaction":{"id":"interaction_streaming_123"}}
        \\
        \\event: done
        \\data: [DONE]
        \\
        \\
    ;

    var call_counts = [_]usize{0};
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = expected_payload,
                .response_status = .ok,
                .response_body = response_body,
            },
        },
        .sequential = false,
        .call_counts = &call_counts,
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
    };
    const input = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };

    const Context = struct {
        chunks_received: usize = 0,
        interaction_created_received: bool = false,
        interaction_completed_received: bool = false,
        model_output_text: std.Io.Writer.Allocating,
        thought_text: std.Io.Writer.Allocating,
        tool_call_arguments_received: bool = false,

        fn callback(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            self.chunks_received += 1;
            switch (chunk.event) {
                .interaction_created => self.interaction_created_received = true,
                .interaction_completed => self.interaction_completed_received = true,
                .step_event => |se| {
                    switch (se.event) {
                        .delta => |d| {
                            switch (d) {
                                .model_output => |mo| {
                                    self.model_output_text.writer.writeAll(mo.text) catch {};
                                },
                                .thought => |t| {
                                    self.thought_text.writer.writeAll(t.text) catch {};
                                },
                                .tool_call => |tc| {
                                    if (tc.arguments.len > 0) {
                                        std.testing.expectEqualStrings("location", tc.arguments[0].name) catch {};
                                        if (std.mem.eql(u8, tc.arguments[0].value.string, "San Francisco")) {
                                            self.tool_call_arguments_received = true;
                                        }
                                    }
                                },
                            }
                        },
                        else => {},
                    }
                },
            }
        }
    };

    var ctx = Context{
        .model_output_text = std.Io.Writer.Allocating.init(allocator),
        .thought_text = std.Io.Writer.Allocating.init(allocator),
    };
    defer ctx.model_output_text.deinit();
    defer ctx.thought_text.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStepStreaming(arena.allocator(), config, input, null, Context.callback, &ctx);
    defer outcome.continuation.deinit();
    const result = outcome.result;
    const continuation = outcome.continuation;

    // Verify callback executions
    try std.testing.expect(ctx.chunks_received > 0);
    try std.testing.expect(ctx.interaction_created_received);
    try std.testing.expect(ctx.interaction_completed_received);
    try std.testing.expectEqualStrings("Hello from streaming!", ctx.model_output_text.written());
    try std.testing.expectEqualStrings("Thinking hard", ctx.thought_text.written());
    //try std.testing.expect(ctx.tool_call_arguments_received);

    // Verify accumulated StepResult
    try std.testing.expectEqual(1, result.model_output.len);
    try std.testing.expectEqualStrings("Hello from streaming!", result.model_output[0].text);
    try std.testing.expectEqual(1, result.thoughts.len);
    try std.testing.expectEqualStrings("Thinking hard", result.thoughts[0].text);
    try std.testing.expectEqual(1, result.tool_calls.len);
    try std.testing.expectEqualStrings("call_999", result.tool_calls[0].id);
    try std.testing.expectEqualStrings("get_weather", result.tool_calls[0].name);
    try std.testing.expectEqual(1, result.tool_calls[0].arguments.len);
    try std.testing.expectEqualStrings("location", result.tool_calls[0].arguments[0].name);
    try std.testing.expectEqualStrings("San Francisco", result.tool_calls[0].arguments[0].value.string);

    const gemini_continuation: *const gemini_types.StepContinuation = @fieldParentPtr("interface", continuation);
    try std.testing.expectEqualStrings("interaction_streaming_123", gemini_continuation.interaction_id);
    try std.testing.expectEqual(1, call_counts[0]);
}

test "Gemini.executeStepStreaming with CRLF line endings" {
    const allocator = std.testing.allocator;

    const expected_payload = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}";
    const response_body_lf =
        \\event: interaction.created
        \\data: {"event_type":"interaction.created","interaction":{"id":"interaction_streaming_123"}}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":0,"step":{"type":"thought"}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":0,"delta":{"type":"thought_summary","content":{"type":"text","text":"Thinking hard"}}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":0}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":1,"step":{"type":"model_output"}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":1,"delta":{"type":"text","text":"Hello from streaming!"}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":1}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":2,"step":{"type":"function_call","id":"call_999","name":"get_weather","arguments":{}}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":2,"delta":{"type":"arguments_delta","arguments":"{\"location\": \"San "}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":2,"delta":{"type":"arguments_delta","arguments":"Francisco\"}"}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":2}
        \\
        \\event: interaction.completed
        \\data: {"event_type":"interaction.completed","interaction":{"id":"interaction_streaming_123"}}
        \\
        \\event: done
        \\data: [DONE]
        \\
    ;

    var response_body_crlf_list: std.ArrayList(u8) = .empty;
    defer response_body_crlf_list.deinit(allocator);
    var it = std.mem.splitScalar(u8, response_body_lf, '\n');
    while (it.next()) |line| {
        try response_body_crlf_list.appendSlice(allocator, line);
        try response_body_crlf_list.appendSlice(allocator, "\r\n");
    }

    var call_counts = [_]usize{0};
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = expected_payload,
                .response_status = .ok,
                .response_body = response_body_crlf_list.items,
            },
        },
        .sequential = false,
        .call_counts = &call_counts,
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
    };
    const input = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };

    const Context = struct {
        chunks_received: usize = 0,
        interaction_created_received: bool = false,
        interaction_completed_received: bool = false,
        model_output_text: std.Io.Writer.Allocating,
        thought_text: std.Io.Writer.Allocating,
        tool_call_arguments_received: bool = false,

        fn callback(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            self.chunks_received += 1;
            switch (chunk.event) {
                .interaction_created => self.interaction_created_received = true,
                .interaction_completed => self.interaction_completed_received = true,
                .step_event => |se| {
                    switch (se.event) {
                        .delta => |d| {
                            switch (d) {
                                .model_output => |mo| {
                                    self.model_output_text.writer.writeAll(mo.text) catch {};
                                },
                                .thought => |t| {
                                    self.thought_text.writer.writeAll(t.text) catch {};
                                },
                                .tool_call => |tc| {
                                    if (tc.arguments.len > 0) {
                                        std.testing.expectEqualStrings("location", tc.arguments[0].name) catch {};
                                        if (std.mem.eql(u8, tc.arguments[0].value.string, "San Francisco")) {
                                            self.tool_call_arguments_received = true;
                                        }
                                    }
                                },
                            }
                        },
                        else => {},
                    }
                },
            }
        }
    };

    var ctx = Context{
        .model_output_text = std.Io.Writer.Allocating.init(allocator),
        .thought_text = std.Io.Writer.Allocating.init(allocator),
    };
    defer ctx.model_output_text.deinit();
    defer ctx.thought_text.deinit();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStepStreaming(arena.allocator(), config, input, null, Context.callback, &ctx);
    defer outcome.continuation.deinit();
    const result = outcome.result;
    const continuation = outcome.continuation;

    // Verify callback executions
    try std.testing.expect(ctx.chunks_received > 0);
    try std.testing.expect(ctx.interaction_created_received);
    try std.testing.expect(ctx.interaction_completed_received);
    try std.testing.expectEqualStrings("Hello from streaming!", ctx.model_output_text.written());
    try std.testing.expectEqualStrings("Thinking hard", ctx.thought_text.written());

    // Verify accumulated StepResult
    try std.testing.expectEqual(1, result.model_output.len);
    try std.testing.expectEqualStrings("Hello from streaming!", result.model_output[0].text);
    try std.testing.expectEqual(1, result.thoughts.len);
    try std.testing.expectEqualStrings("Thinking hard", result.thoughts[0].text);
    try std.testing.expectEqual(1, result.tool_calls.len);
    try std.testing.expectEqualStrings("call_999", result.tool_calls[0].id);
    try std.testing.expectEqualStrings("get_weather", result.tool_calls[0].name);
    try std.testing.expectEqual(1, result.tool_calls[0].arguments.len);
    try std.testing.expectEqualStrings("location", result.tool_calls[0].arguments[0].name);
    try std.testing.expectEqualStrings("San Francisco", result.tool_calls[0].arguments[0].value.string);

    const gemini_continuation: *const gemini_types.StepContinuation = @fieldParentPtr("interface", continuation);
    try std.testing.expectEqualStrings("interaction_streaming_123", gemini_continuation.interaction_id);
    try std.testing.expectEqual(1, call_counts[0]);
}

test "Gemini.executeStep returns function call" {
    const allocator = std.testing.allocator;

    const response_json =
        \\{
        \\  "id": "interaction_fc",
        \\  "steps": [
        \\    {
        \\      "type": "function_call",
        \\      "id": "call_abc",
        \\      "name": "get_weather",
        \\      "arguments": {
        \\        "location": "Miami"
        \\      }
        \\    }
        \\  ]
        \\}
    ;

    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-model\",\"input\":[],\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":false}",
                .response_status = .ok,
                .response_body = response_json,
            },
        },
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-model", .display_name = "Gemini Model" },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStep(arena.allocator(), config, &.{}, null);
    defer outcome.continuation.deinit();
    const result = outcome.result;
    const gemini_continuation: *const gemini_types.StepContinuation = @fieldParentPtr("interface", outcome.continuation);
    try std.testing.expectEqualStrings("interaction_fc", gemini_continuation.interaction_id);
    try std.testing.expectEqual(1, result.tool_calls.len);
    try std.testing.expectEqualStrings("call_abc", result.tool_calls[0].id);
    try std.testing.expectEqualStrings("get_weather", result.tool_calls[0].name);
    try std.testing.expectEqual(1, result.tool_calls[0].arguments.len);
    try std.testing.expectEqualStrings("location", result.tool_calls[0].arguments[0].name);
    try std.testing.expectEqualStrings("Miami", result.tool_calls[0].arguments[0].value.string);
}

test "Gemini.executeStepStreaming multiple interaction_created" {
    const allocator = std.testing.allocator;

    const CallbackState = struct {
        fn callback(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx_ptr;
            _ = chunk;
        }
    };

    const payload =
        \\data: {"event_type": "interaction.created", "interaction": {"id": "int_1"}}
        \\
        \\data: {"event_type": "interaction.created", "interaction": {"id": "int_2"}}
        \\
        \\
    ;
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-model\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = payload,
            },
        },
    };
    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();
    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-model", .display_name = "Gemini Model" },
    };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.BadResponse, p.executeStepStreaming(arena.allocator(), config, &.{}, null, CallbackState.callback, null));
}

test "Gemini.executeStepStreaming duplicate step start" {
    const allocator = std.testing.allocator;

    const CallbackState = struct {
        fn callback(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx_ptr;
            _ = chunk;
        }
    };

    const payload =
        \\data: {"event_type": "step.start", "index": 0, "step": {"type": "thought"}}
        \\
        \\data: {"event_type": "step.start", "index": 0, "step": {"type": "thought"}}
        \\
        \\
    ;
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-model\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = payload,
            },
        },
    };
    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();
    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-model", .display_name = "Gemini Model" },
    };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.BadResponse, p.executeStepStreaming(arena.allocator(), config, &.{}, null, CallbackState.callback, null));
}

test "Gemini.executeStepStreaming delta for non-existent step index" {
    const allocator = std.testing.allocator;

    const CallbackState = struct {
        fn callback(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx_ptr;
            _ = chunk;
        }
    };

    const payload =
        \\data: {"event_type": "step.delta", "index": 5, "delta": {"type": "text", "text": "foo"}}
        \\
        \\
    ;
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-model\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = payload,
            },
        },
    };
    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();
    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-model", .display_name = "Gemini Model" },
    };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.BadResponse, p.executeStepStreaming(arena.allocator(), config, &.{}, null, CallbackState.callback, null));
}

test "Gemini.executeStepStreaming mismatched interaction completed ID" {
    const allocator = std.testing.allocator;

    const CallbackState = struct {
        fn callback(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx_ptr;
            _ = chunk;
        }
    };

    const payload =
        \\data: {"event_type": "interaction.created", "interaction": {"id": "int_1"}}
        \\
        \\data: {"event_type": "interaction.completed", "interaction": {"id": "int_mismatch"}}
        \\
        \\
    ;
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-model\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = payload,
            },
        },
    };
    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();
    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-model", .display_name = "Gemini Model" },
    };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.BadResponse, p.executeStepStreaming(arena.allocator(), config, &.{}, null, CallbackState.callback, null));
}

test "Gemini.executeStepStreaming fallback interaction ID to unknown" {
    const allocator = std.testing.allocator;

    const CallbackState = struct {
        fn callback(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx_ptr;
            _ = chunk;
        }
    };

    const payload =
        \\data: {"event_type": "step.start", "index": 0, "step": {"type": "thought"}}
        \\
        \\
    ;
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-model\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = payload,
            },
        },
    };
    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();
    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-model", .display_name = "Gemini Model" },
    };
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const outcome = try p.executeStepStreaming(arena.allocator(), config, &.{}, null, CallbackState.callback, null);
    defer outcome.continuation.deinit();
    const gemini_continuation: *const gemini_types.StepContinuation = @fieldParentPtr("interface", outcome.continuation);
    try std.testing.expectEqualStrings("unknown", gemini_continuation.interaction_id);
}

test "StepContinuation.init OOM" {
    try std.testing.expectError(error.OutOfMemory, gemini_types.StepContinuation.init(std.testing.failing_allocator, "id"));
}

test "Gemini.executeStepStreaming malformed stream payload" {
    const allocator = std.testing.allocator;

    const expected_payload = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}";
    const response_body =
        \\event: step.delta
        \\data: {invalid_json
        \\
        \\
    ;

    var call_counts = [_]usize{0};
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = expected_payload,
                .response_status = .ok,
                .response_body = response_body,
            },
        },
        .sequential = false,
        .call_counts = &call_counts,
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
    };
    const input = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };

    const CallbackState = struct {
        fn callback(ctx: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            _ = ctx;
            _ = chunk;
        }
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.BadResponse, p.executeStepStreaming(arena.allocator(), config, input, null, CallbackState.callback, null));
}

test "Gemini.executeStep with system prompt" {
    const allocator = std.testing.allocator;

    const expected_payload = "{\"model\":\"gemini-2.0-flash\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"Hello\"}]}],\"system_instruction\":\"You are a helpful assistant.\",\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":false}";
    const response_json =
        \\{
        \\  "id": "interaction_sp",
        \\  "steps": [
        \\    {
        \\      "type": "model_output",
        \\      "content": [
        \\        {
        \\          "type": "text",
        \\          "text": "Hello user!"
        \\        }
        \\      ]
        \\    }
        \\  ]
        \\}
    ;

    var call_counts = [_]usize{0};
    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = expected_payload,
                .response_status = .ok,
                .response_body = response_json,
            },
        },
        .sequential = false,
        .call_counts = &call_counts,
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const config = llm.types.SessionConfig{
        .model = .{ .id = "gemini-2.0-flash", .display_name = "Gemini 2.0 Flash" },
        .system_prompt = "You are a helpful assistant.",
    };
    const input = &[_]llm.types.Step{
        .{ .prompt = "Hello" },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStep(arena.allocator(), config, input, null);
    defer outcome.continuation.deinit();

    try std.testing.expectEqual(1, call_counts[0]);
}

test "Gemini OOM cleanup across listModels, executeStep, and executeStepStreaming" {
    const base_alloc = std.testing.allocator;
    const models_json = "{\"models\":[{\"name\":\"models/g\",\"version\":\"1.0\",\"displayName\":\"G\",\"description\":\"d\",\"inputTokenLimit\":1,\"outputTokenLimit\":1}]}";
    const step_json = "{\"id\":\"i_1\",\"steps\":[{\"type\":\"function_call\",\"id\":\"c1\",\"name\":\"f\",\"arguments\":{\"a\":1}}]}";
    const stream_body =
        "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"i_s\"}}\n\n" ++
        "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"function_call\",\"id\":\"c1\",\"name\":\"f\",\"arguments\":{}}}\n\n" ++
        "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"arguments_delta\",\"arguments\":\"{\\\"a\\\":1}\"}}\n\n" ++
        "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"i_s\"}}\n\n";

    // listModels
    {
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
            const alloc = failing.allocator();
            var mock_client = testing.MockHttpClient{
                .allocator = alloc,
                .expectations = &.{.{
                    .expected_scheme = "https",
                    .expected_host = "generativelanguage.googleapis.com",
                    .expected_path = "/v1beta/models",
                    .expected_query = "key=K",
                    .expected_method = .GET,
                    .expected_payload = null,
                    .response_status = .ok,
                    .response_body = models_json,
                }},
            };
            var prov = MakeProvider(testing.MockHttpClient).init(alloc, &mock_client, "K") catch |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            defer prov.deinit();
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            _ = prov.provider().listModels(arena.allocator()) catch |err| {
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expect(err == error.OutOfMemory or err == error.HttpRequestFailed);
                continue;
            };
            break;
        }
    }

    // executeStep
    {
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
            const alloc = failing.allocator();
            var mock_client = testing.MockHttpClient{
                .allocator = alloc,
                .expectations = &.{.{
                    .expected_scheme = "https",
                    .expected_host = "generativelanguage.googleapis.com",
                    .expected_path = "/v1beta/interactions",
                    .expected_query = "key=K",
                    .expected_method = .POST,
                    .expected_payload = "{\"model\":\"m\",\"input\":[],\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":false}",
                    .response_status = .ok,
                    .response_body = step_json,
                }},
            };
            var prov = MakeProvider(testing.MockHttpClient).init(alloc, &mock_client, "K") catch |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            defer prov.deinit();
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            const outcome = prov.provider().executeStep(
                arena.allocator(),
                .{ .model = .{ .id = "m", .display_name = "M" } },
                &.{},
                null,
            ) catch |err| {
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expect(err == error.OutOfMemory or err == error.HttpRequestFailed);
                continue;
            };
            outcome.continuation.deinit();
            break;
        }
    }

    // executeStepStreaming
    {
        const NoopCb = struct {
            fn cb(_: ?*anyopaque, _: llm.types.StreamingChunk) void {}
        };
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
            const alloc = failing.allocator();
            var mock_client = testing.MockHttpClient{
                .allocator = alloc,
                .expectations = &.{.{
                    .expected_scheme = "https",
                    .expected_host = "generativelanguage.googleapis.com",
                    .expected_path = "/v1beta/interactions",
                    .expected_query = "key=K",
                    .expected_method = .POST,
                    .expected_payload = "{\"model\":\"m\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                    .response_status = .ok,
                    .response_body = stream_body,
                }},
            };
            var prov = MakeProvider(testing.MockHttpClient).init(alloc, &mock_client, "K") catch |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            defer prov.deinit();
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            const outcome = prov.provider().executeStepStreaming(
                arena.allocator(),
                .{ .model = .{ .id = "m", .display_name = "M" } },
                &.{},
                null,
                NoopCb.cb,
                null,
            ) catch |err| {
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expect(err == error.OutOfMemory or err == error.HttpRequestFailed or err == error.BadResponse);
                continue;
            };
            outcome.continuation.deinit();
            break;
        }
    }
}

test "Gemini independent scratch vs arena OOM cleanup" {
    const base_alloc = std.testing.allocator;
    const models_json = "{\"models\":[{\"name\":\"models/g\",\"version\":\"1.0\",\"displayName\":\"G\",\"description\":\"d\",\"inputTokenLimit\":1,\"outputTokenLimit\":1}]}";
    const step_json = "{\"id\":\"i_1\",\"steps\":[{\"type\":\"thought\",\"summary\":[{\"type\":\"text\",\"text\":\"thinking\"}]},{\"type\":\"model_output\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]},{\"type\":\"function_call\",\"id\":\"c1\",\"name\":\"f\",\"arguments\":{\"a\":1,\"b\":\"two\"}}]}";
    const stream_body =
        "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"i_s\"}}\n\n" ++
        "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"thought\"}}\n\n" ++
        "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"thought_summary\",\"content\":{\"type\":\"text\",\"text\":\"hmm\"}}}\n\n" ++
        "data: {\"event_type\":\"step.start\",\"index\":1,\"step\":{\"type\":\"model_output\"}}\n\n" ++
        "data: {\"event_type\":\"step.delta\",\"index\":1,\"delta\":{\"type\":\"text\",\"text\":\"hello\"}}\n\n" ++
        "data: {\"event_type\":\"step.start\",\"index\":2,\"step\":{\"type\":\"function_call\",\"id\":\"c1\",\"name\":\"f\",\"arguments\":{}}}\n\n" ++
        "data: {\"event_type\":\"step.delta\",\"index\":2,\"delta\":{\"type\":\"arguments_delta\",\"arguments\":\"{\\\"a\\\":1}\"}}\n\n" ++
        "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"i_s\"}}\n\n";

    // 1. Arena-only OOM for listModels (self.allocator is base_alloc).
    {
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var mock_client = testing.MockHttpClient{
                .allocator = base_alloc,
                .expectations = &.{.{
                    .expected_scheme = "https",
                    .expected_host = "generativelanguage.googleapis.com",
                    .expected_path = "/v1beta/models",
                    .expected_query = "key=K",
                    .expected_method = .GET,
                    .expected_payload = null,
                    .response_status = .ok,
                    .response_body = models_json,
                }},
            };
            var prov = try MakeProvider(testing.MockHttpClient).init(base_alloc, &mock_client, "K");
            defer prov.deinit();

            var backing_arena = std.heap.ArenaAllocator.init(base_alloc);
            defer backing_arena.deinit();
            var failing_arena = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

            _ = prov.provider().listModels(failing_arena.allocator()) catch |err| {
                try std.testing.expect(failing_arena.has_induced_failure);
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            break;
        }
    }

    // 2. Arena-only OOM for executeStep (self.allocator is base_alloc; StepContinuation must not leak).
    {
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var mock_client = testing.MockHttpClient{
                .allocator = base_alloc,
                .expectations = &.{.{
                    .expected_scheme = "https",
                    .expected_host = "generativelanguage.googleapis.com",
                    .expected_path = "/v1beta/interactions",
                    .expected_query = "key=K",
                    .expected_method = .POST,
                    .expected_payload = "{\"model\":\"m\",\"input\":[],\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":false}",
                    .response_status = .ok,
                    .response_body = step_json,
                }},
            };
            var prov = try MakeProvider(testing.MockHttpClient).init(base_alloc, &mock_client, "K");
            defer prov.deinit();

            var backing_arena = std.heap.ArenaAllocator.init(base_alloc);
            defer backing_arena.deinit();
            var failing_arena = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

            const outcome = prov.provider().executeStep(
                failing_arena.allocator(),
                .{ .model = .{ .id = "m", .display_name = "M" } },
                &.{},
                null,
            ) catch |err| {
                try std.testing.expect(failing_arena.has_induced_failure);
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            outcome.continuation.deinit();
            break;
        }
    }

    // 3. Arena-only OOM for executeStepStreaming (step_accumulators and StepContinuation on base_alloc must not leak).
    {
        const NoopCb = struct {
            fn cb(_: ?*anyopaque, _: llm.types.StreamingChunk) void {}
        };
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var mock_client = testing.MockHttpClient{
                .allocator = base_alloc,
                .expectations = &.{.{
                    .expected_scheme = "https",
                    .expected_host = "generativelanguage.googleapis.com",
                    .expected_path = "/v1beta/interactions",
                    .expected_query = "key=K",
                    .expected_method = .POST,
                    .expected_payload = "{\"model\":\"m\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                    .response_status = .ok,
                    .response_body = stream_body,
                }},
            };
            var prov = try MakeProvider(testing.MockHttpClient).init(base_alloc, &mock_client, "K");
            defer prov.deinit();

            var backing_arena = std.heap.ArenaAllocator.init(base_alloc);
            defer backing_arena.deinit();
            var failing_arena = std.testing.FailingAllocator.init(backing_arena.allocator(), .{ .fail_index = fail_idx });

            const outcome = prov.provider().executeStepStreaming(
                failing_arena.allocator(),
                .{ .model = .{ .id = "m", .display_name = "M" } },
                &.{},
                null,
                NoopCb.cb,
                null,
            ) catch |err| {
                try std.testing.expect(failing_arena.has_induced_failure);
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            outcome.continuation.deinit();
            break;
        }
    }

    // 4. Scratch-only OOM for executeStepStreaming (arena is non-failing base_alloc).
    {
        const NoopCb = struct {
            fn cb(_: ?*anyopaque, _: llm.types.StreamingChunk) void {}
        };
        var fail_idx: usize = 0;
        while (true) : (fail_idx += 1) {
            var failing = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = fail_idx });
            const scratch = failing.allocator();
            var mock_client = testing.MockHttpClient{
                .allocator = scratch,
                .expectations = &.{.{
                    .expected_scheme = "https",
                    .expected_host = "generativelanguage.googleapis.com",
                    .expected_path = "/v1beta/interactions",
                    .expected_query = "key=K",
                    .expected_method = .POST,
                    .expected_payload = "{\"model\":\"m\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                    .response_status = .ok,
                    .response_body = stream_body,
                }},
            };
            var prov = MakeProvider(testing.MockHttpClient).init(scratch, &mock_client, "K") catch |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                continue;
            };
            defer prov.deinit();

            var arena = std.heap.ArenaAllocator.init(base_alloc);
            defer arena.deinit();

            const outcome = prov.provider().executeStepStreaming(
                arena.allocator(),
                .{ .model = .{ .id = "m", .display_name = "M" } },
                &.{},
                null,
                NoopCb.cb,
                null,
            ) catch |err| {
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expect(err == error.OutOfMemory or err == error.HttpRequestFailed or err == error.BadResponse);
                continue;
            };
            outcome.continuation.deinit();
            break;
        }
    }
}

test "Gemini.executeStepStreaming zero-arg function_call without arguments_delta" {
    const allocator = std.testing.allocator;

    const response_body =
        \\event: interaction.created
        \\data: {"event_type":"interaction.created","interaction":{"id":"interaction_zero_arg"}}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":0,"step":{"type":"function_call","id":"call_1","name":"write_todo","arguments":{}}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":0,"delta":{"type":"arguments_delta","arguments":"{\"content\":\"- Fetch channels\"}"}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":0}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":1,"step":{"type":"function_call","id":"call_2","name":"mattermost-bridge_get_channels","arguments":{}}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":1}
        \\
        \\event: interaction.completed
        \\data: {"event_type":"interaction.completed","interaction":{"id":"interaction_zero_arg"}}
        \\
        \\
    ;

    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-helium\",\"input\":[{\"type\":\"user_input\",\"content\":[{\"type\":\"text\",\"text\":\"List channels.\"}]}],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = response_body,
            },
        },
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const CallbackState = struct {
        tool_starts: usize = 0,
        fn cb(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            if (chunk.event == .step_event and chunk.event.step_event.event == .start and chunk.event.step_event.event.start == .tool_call) {
                self.tool_starts += 1;
            }
        }
    };

    var cb_state: CallbackState = .{};
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStepStreaming(
        arena.allocator(),
        .{ .model = .{ .id = "gemini-helium", .display_name = "Gemini Helium" } },
        &.{.{ .prompt = "List channels." }},
        null,
        CallbackState.cb,
        &cb_state,
    );
    defer outcome.continuation.deinit();

    try std.testing.expectEqual(@as(usize, 2), cb_state.tool_starts);
    try std.testing.expectEqual(@as(usize, 2), outcome.result.tool_calls.len);

    try std.testing.expectEqualStrings("call_1", outcome.result.tool_calls[0].id);
    try std.testing.expectEqualStrings("write_todo", outcome.result.tool_calls[0].name);
    try std.testing.expectEqual(@as(usize, 1), outcome.result.tool_calls[0].arguments.len);
    try std.testing.expectEqualStrings("content", outcome.result.tool_calls[0].arguments[0].name);
    try std.testing.expectEqualStrings("- Fetch channels", outcome.result.tool_calls[0].arguments[0].value.string);

    try std.testing.expectEqualStrings("call_2", outcome.result.tool_calls[1].id);
    try std.testing.expectEqualStrings("mattermost-bridge_get_channels", outcome.result.tool_calls[1].name);
    try std.testing.expectEqual(@as(usize, 0), outcome.result.tool_calls[1].arguments.len);
}

test "Gemini.executeStepStreaming inline function_call arguments without arguments_delta" {
    const allocator = std.testing.allocator;

    const response_body =
        \\event: interaction.created
        \\data: {"event_type":"interaction.created","interaction":{"id":"interaction_inline"}}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":0,"step":{"type":"function_call","id":"call_inline","name":"lookup_user","arguments":{"id":"u_1","name":"Alice","limit":5}}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":0}
        \\
        \\event: interaction.completed
        \\data: {"event_type":"interaction.completed","interaction":{"id":"interaction_inline"}}
        \\
        \\
    ;

    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-helium\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = response_body,
            },
        },
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const CallbackState = struct {
        saw_start: bool = false,
        delta_arg_count: usize = 0,

        fn cb(ctx_ptr: ?*anyopaque, chunk: llm.types.StreamingChunk) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr.?));
            if (chunk.event != .step_event) return;
            switch (chunk.event.step_event.event) {
                .start => |s| {
                    if (s == .tool_call) self.saw_start = true;
                },
                .delta => |d| {
                    if (d == .tool_call) self.delta_arg_count += d.tool_call.arguments.len;
                },
                .end => {},
            }
        }
    };

    var cb_state: CallbackState = .{};
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const outcome = try p.executeStepStreaming(
        arena.allocator(),
        .{ .model = .{ .id = "gemini-helium", .display_name = "Gemini Helium" } },
        &.{},
        null,
        CallbackState.cb,
        &cb_state,
    );
    defer outcome.continuation.deinit();

    try std.testing.expect(cb_state.saw_start);
    try std.testing.expectEqual(@as(usize, 3), cb_state.delta_arg_count);

    try std.testing.expectEqual(@as(usize, 1), outcome.result.tool_calls.len);
    const tc = outcome.result.tool_calls[0];
    try std.testing.expectEqualStrings("call_inline", tc.id);
    try std.testing.expectEqualStrings("lookup_user", tc.name);
    try std.testing.expectEqual(@as(usize, 3), tc.arguments.len);

    var found_id = false;
    var found_name = false;
    var found_limit = false;
    for (tc.arguments) |arg| {
        if (std.mem.eql(u8, arg.name, "id")) {
            try std.testing.expectEqualStrings("u_1", arg.value.string);
            found_id = true;
        } else if (std.mem.eql(u8, arg.name, "name")) {
            try std.testing.expectEqualStrings("Alice", arg.value.string);
            found_name = true;
        } else if (std.mem.eql(u8, arg.name, "limit")) {
            try std.testing.expectEqual(@as(i64, 5), arg.value.integer);
            found_limit = true;
        }
    }
    try std.testing.expect(found_id and found_name and found_limit);
}

test "Gemini.executeStepStreaming malformed non-empty arguments_delta returns BadResponse" {
    const allocator = std.testing.allocator;

    const response_body =
        \\event: interaction.created
        \\data: {"event_type":"interaction.created","interaction":{"id":"interaction_bad_args"}}
        \\
        \\event: step.start
        \\data: {"event_type":"step.start","index":0,"step":{"type":"function_call","id":"call_bad","name":"get_weather","arguments":{}}}
        \\
        \\event: step.delta
        \\data: {"event_type":"step.delta","index":0,"delta":{"type":"arguments_delta","arguments":"{\"location\":"}}
        \\
        \\event: step.stop
        \\data: {"event_type":"step.stop","index":0}
        \\
        \\event: interaction.completed
        \\data: {"event_type":"interaction.completed","interaction":{"id":"interaction_bad_args"}}
        \\
        \\
    ;

    var mock_client = testing.MockHttpClient{
        .allocator = allocator,
        .expectations = &.{
            .{
                .expected_scheme = "https",
                .expected_host = "generativelanguage.googleapis.com",
                .expected_path = "/v1beta/interactions",
                .expected_query = "key=TEST_API_KEY",
                .expected_method = .POST,
                .expected_payload = "{\"model\":\"gemini-helium\",\"input\":[],\"system_instruction\":null,\"previous_interaction_id\":null,\"generation_config\":{\"thinking_summaries\":\"auto\"},\"tools\":[],\"stream\":true}",
                .response_status = .ok,
                .response_body = response_body,
            },
        },
    };

    var prov = try MakeProvider(testing.MockHttpClient).init(allocator, &mock_client, "TEST_API_KEY");
    const p = prov.provider();
    defer p.deinit();

    const Noop = struct {
        fn cb(_: ?*anyopaque, _: llm.types.StreamingChunk) void {}
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    try std.testing.expectError(error.BadResponse, p.executeStepStreaming(
        arena.allocator(),
        .{ .model = .{ .id = "gemini-helium", .display_name = "Gemini Helium" } },
        &.{},
        null,
        Noop.cb,
        null,
    ));
}
