// Package scriptedmodel is a fake model that plays back preset replies,
// including tool calls. It needs no network or account. Requests go through
// the real OpenAI Responses provider to an in-memory server, so agents see the
// same events as with a real model:
//
//	model, server := scriptedmodel.New(t,
//		scriptedmodel.Turn{ToolCalls: []scriptedmodel.ToolCall{
//			{Name: "read", Args: map[string]any{"path": "add.go"}},
//		}},
//		scriptedmodel.Turn{Text: "Add subtracts."},
//	)
//	a := agent.NewAgent(&agent.AgentOptions{
//		InitialState: &agent.InitialAgentState{Model: &model, Tools: tools},
//		ResolveAuth:  scriptedmodel.Auth,
//	})
//
// baseAgent.CreateAgentSession takes stored credentials instead of Auth:
//
//	result, err := baseAgent.CreateAgentSession(ctx, baseAgent.CreateAgentSessionOptions{
//		Model:       model,
//		Credentials: scriptedmodel.Credentials(t, model),
//		Tools:       tools,
//	})
//
// To script failures or other events, use providertest and openairesponses
// directly.
package scriptedmodel

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"testing"

	"github.com/ColeBurch/burrow/ai"
	"github.com/ColeBurch/burrow/ai/providertest"
	"github.com/ColeBurch/burrow/ai/providertest/openairesponses"
)

// Turn is the model's reply to one request: Text, if any, and then ToolCalls.
type Turn struct {
	Text      string
	ToolCalls []ToolCall
}

// ToolCall asks the agent to run a tool. Args is encoded as the call's JSON
// arguments, so it should encode to an object.
type ToolCall struct {
	Name string
	Args any
}

// New returns a model that answers the nth request with turns[n], and the
// server that records the requests. It fails t if the agent makes more
// requests than there are turns, or fewer by the time the test ends.
//
// The model's context window is large enough that short scripts do not trigger
// compaction, which would use up a turn. Tests may change it.
func New(t testing.TB, turns ...Turn) (ai.Model[ai.API], *providertest.Server) {
	t.Helper()
	handlers := make([]http.Handler, len(turns))
	calls := 0
	for i, turn := range turns {
		var events [][]string
		if turn.Text != "" {
			events = append(events, openairesponses.Text(fmt.Sprintf("msg_%d", i+1), turn.Text))
		}
		for _, call := range turn.ToolCalls {
			args, err := json.Marshal(call.Args)
			if err != nil {
				t.Fatalf("scriptedmodel: encode arguments of %s in turn %d: %v", call.Name, i+1, err)
			}
			calls++
			events = append(events, openairesponses.ToolCall(
				fmt.Sprintf("call_%d", calls), fmt.Sprintf("fc_%d", calls), call.Name, string(args)))
		}
		events = append(events, openairesponses.Completed(
			fmt.Sprintf("resp_%d", i+1), openairesponses.Usage{Input: 10, Output: 5}))
		handlers[i] = openairesponses.Reply(events...)
	}

	sequence := providertest.Sequence(t, handlers...)
	server := providertest.NewServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// A request past the last turn fails once, without retries.
		w.Header().Set("x-should-retry", "false")
		sequence.ServeHTTP(w, r)
	}))
	t.Cleanup(func() {
		if n := len(server.Requests()); n < len(turns) {
			t.Errorf("scriptedmodel: the agent made %d requests; the script has %d turns", n, len(turns))
		}
	})

	openairesponses.Register()
	model := openairesponses.Model()
	model.ContextWindow = 200_000
	return server.Route(t, model), server
}

// fakeKey is an API key for the provider, which requires one. The server does
// not check it.
const fakeKey = "test-key"

// Auth is a ResolveAuth function that returns a fake API key.
func Auth(context.Context, ai.Model[ai.API]) (ai.ModelAuth, error) {
	key := fakeKey
	return ai.ModelAuth{APIKey: &key}, nil
}

// Credentials returns a store that is logged in to model's provider with a
// fake API key, for code that resolves auth from stored credentials.
func Credentials(t testing.TB, model ai.Model[ai.API]) ai.CredentialStore {
	t.Helper()
	store := ai.NewInMemoryCredentialStore()
	if _, err := store.Modify(context.Background(), model.Provider, func(*ai.Credential) (*ai.Credential, error) {
		return &ai.Credential{Type: ai.CredentialAPIKey, Key: fakeKey}, nil
	}); err != nil {
		t.Fatalf("scriptedmodel: store the fake API key: %v", err)
	}
	return store
}
