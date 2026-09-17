//go:build manual

package onnxruntime_go

import (
	"os"
	"testing"
)

// TestSharedWeightsEndToEnd exercises the shared-initializer APIs end-to-end
// against the patched onnxruntime static library. It extracts every constant
// initializer from a source session, destroys the source session, then builds
// two independent target sessions that share the same (user-owned) weight
// buffers via SessionOptions.AddInitializer. The test asserts the patched
// library resolves the new OrtApi slots and that session creation succeeds
// with the injected initializers.
//
// Run with:
//
//	CGO_LDFLAGS="-L<dir>/lib -l:libonnxruntime.a -lpthread -ldl -lm" \
//	  go test -tags static,manual -run TestSharedWeightsEndToEnd -v .
//
// ORT_MODEL must point at a model that contains constant initializers
// (e.g. InfiniFlow/deepdoc rec.ort or det.ort).
func TestSharedWeightsEndToEnd(t *testing.T) {
	modelPath := os.Getenv("ORT_MODEL")
	if modelPath == "" {
		t.Skip("ORT_MODEL not set; skipping manual shared-weights test")
	}
	if err := InitializeEnvironment(); err != nil {
		t.Fatalf("InitializeEnvironment: %v", err)
	}
	defer DestroyEnvironment()

	// 1. Build a source session at the C level (no I/O tensor specs needed).
	srcSession, err := createCSessionFromFile(modelPath, nil)
	if err != nil {
		t.Fatalf("create source session: %v", err)
	}
	src := &AdvancedSession{ortSession: srcSession}
	defer src.Destroy()

	// 2. Extract every constant initializer.
	count, err := src.GetInitializerCount()
	if err != nil {
		t.Fatalf("GetInitializerCount: %v", err)
	}
	if count == 0 {
		t.Fatalf("model %s has no constant initializers to share", modelPath)
	}
	t.Logf("model %s exposes %d constant initializers", modelPath, count)

	shared := make([]*SharedInitializer, 0, count)
	names := make([]string, 0, count)
	for i := 0; i < count; i++ {
		name, err := src.GetInitializerName(i)
		if err != nil {
			t.Fatalf("GetInitializerName(%d): %v", i, err)
		}
		val, err := src.GetInitializer(name)
		if err != nil {
			t.Fatalf("GetInitializer(%q): %v", name, err)
		}
		names = append(names, name)
		shared = append(shared, val)
	}

	// 3. The source session's own copy is no longer needed; destroy it. The
	//    extracted initializers must outlive every consumer session.
	src.Destroy()

	// 4. Build two independent target sessions sharing the same weight buffers.
	for s := 0; s < 2; s++ {
		opts, err := NewSessionOptions()
		if err != nil {
			t.Fatalf("NewSessionOptions: %v", err)
		}
		for i, name := range names {
			if err := opts.AddInitializer(name, shared[i]); err != nil {
				opts.Destroy()
				t.Fatalf("AddInitializer(%q) into target %d: %v", name, s, err)
			}
		}
		tgtSession, err := createCSessionFromFile(modelPath, opts)
		if err != nil {
			opts.Destroy()
			t.Fatalf("create target session %d with shared initializers: %v", s, err)
		}
		tgt := &AdvancedSession{ortSession: tgtSession}
		tgt.Destroy()
		if err := opts.Destroy(); err != nil {
			t.Fatalf("destroy target %d options: %v", s, err)
		}
		t.Logf("target session %d built successfully sharing %d weight buffers", s, len(shared))
	}

	// 5. Free the user-owned weight buffers once no session references them.
	for i, v := range shared {
		if err := v.Destroy(); err != nil {
			t.Fatalf("destroy shared initializer %d: %v", i, err)
		}
	}
}
