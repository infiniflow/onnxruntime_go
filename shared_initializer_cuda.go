//go:build cuda && static && !windows

package onnxruntime_go

/*
#include <stdlib.h>
#include "onnxruntime_wrapper.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// GetInitializerOnDevice extracts a constant initializer from a CUDA session
// into a user-owned CUDA-memory SharedInitializer. When the returned value is
// injected into other CUDA sessions via AddInitializer, ORT's device check
// accepts it and shares the single GPU buffer across all of them (zero-copy),
// instead of each session re-uploading its own weight copy.
//
// Only initializers planned on the CUDA device are supported; weights that ORT
// keeps on CPU return an error and must be left to the default path.
//
// The underlying CUDA buffer is process-scoped (the DeepDoc weight cache never
// releases weights, matching the CPU path). Do NOT call Destroy on a value from
// this function while any session referencing it is alive; in practice the
// process holds these values until exit.
func (s *AdvancedSession) GetInitializerOnDevice(name string, deviceID int) (*SharedInitializer, error) {
	if s.ortSession == nil {
		return nil, fmt.Errorf("the session is not initialized")
	}
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	var out *C.OrtValue
	status := C.SessionGetInitializerOnDevice(s.ortSession, cName, C.int(deviceID), &out)
	if status != nil {
		return nil, statusToError(status)
	}
	return &SharedInitializer{ortValue: out, ownsCUDA: true}, nil
}
