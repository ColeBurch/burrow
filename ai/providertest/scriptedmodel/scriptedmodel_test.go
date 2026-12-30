package scriptedmodel

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ColeBurch/burrow/ai"
)

// recordingTB records Errorf calls and holds cleanups for the test to run,
// instead of failing the test.
type recordingTB struct {
	testing.TB
	errors   []string
	cleanups []func()
}

func (r *recordingTB) Errorf(format string, args ...any) {
	r.errors = append(r.errors, fmt.Sprintf(format, args...))
}

func (r *recordingTB) Cleanup(f func()) { r.cleanups = append(r.cleanups, f) }

func (r *recordingTB) finish() {
	for i := len(r.cleanups) - 1; i >= 0; i-- {
		r.cleanups[i]()
	}
}

func TestScriptLengthMustMatchRequests(t *testing.T) {
	tests := []struct {
		name     string
		requests int
		want     string
	}{
		{"too few requests", 1, "made 1 requests; the script has 2 turns"},
		{"exact", 2, ""},
		{"too many requests", 3, "unexpected request 3"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			tb := &recordingTB{TB: t}
			model, _ := New(tb, Turn{Text: "one"}, Turn{Text: "two"})
			auth, err := Auth(t.Context(), model)
			if err != nil {
				t.Fatal(err)
			}
			for i := range test.requests {
				_, err := ai.Complete(model, ai.ModelContext{}, &ai.StreamOptions{Signal: t.Context(), ApiKey: auth.APIKey})
				if pastEnd := i >= 2; (err != nil) != pastEnd {
					t.Errorf("request %d error = %v, want error: %v", i+1, err, pastEnd)
				}
			}
			tb.finish()

			// One error at most: the provider must not retry a request past
			// the end of the script.
			if test.want == "" {
				if len(tb.errors) != 0 {
					t.Errorf("test errors = %q, want none", tb.errors)
				}
			} else if len(tb.errors) != 1 || !strings.Contains(tb.errors[0], test.want) {
				t.Errorf("test errors = %q, want one containing %q", tb.errors, test.want)
			}
		})
	}
}
