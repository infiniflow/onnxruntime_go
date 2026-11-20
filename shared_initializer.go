package onnxruntime_go

/*
#include "onnxruntime_wrapper.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// Shared-initializer support (custom): extract constant model weights
// (initializers) from one session and inject them into other sessions so that
// a single copy of the weight buffer is shared in memory instead of each
// session deserializing its own copy.
//
// These APIs build on top of the upstream AddInitializer API plus three custom
// OrtApi slots (SessionGetInitializerCount / SessionGetInitializerName /
// SessionGetInitializer) that are patched into the onnxruntime static library
// built by infiniflow/ragflow-build.

// AddInitializer registers a pre-loaded constant initializer (weight) that the
// session created from these options will share in memory, rather than
// deserializing its own copy of the weight. The value must be a
// *SharedInitializer obtained from a session via AdvancedSession.GetInitializer,
// and both the value and its underlying weight buffer must outlive every
// session the initializer is injected into. The name must match the
// initializer's name in the model graph.
func (o *SessionOptions) AddInitializer(name string, value *SharedInitializer) error {
	if o.o == nil {
		return fmt.Errorf("The SessionOptions are not initialized")
	}
	if value == nil || value.ortValue == nil {
		return fmt.Errorf("The initializer value is not initialized")
	}
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	status := C.AddInitializer(o.o, cName, value.ortValue)
	if status != nil {
		return statusToError(status)
	}
	return nil
}

// GetInitializerCount returns the number of constant initializers in the
// session's graph. Each can be extracted with GetInitializer and shared across
// sessions via SessionOptions.AddInitializer.
func (s *AdvancedSession) GetInitializerCount() (int, error) {
	if s.ortSession == nil {
		return 0, fmt.Errorf("The session is not initialized")
	}
	var out C.size_t
	status := C.SessionGetInitializerCount(s.ortSession, &out)
	if status != nil {
		return 0, statusToError(status)
	}
	return int(out), nil
}

// GetInitializerName returns the name of the constant initializer at the given
// index (0 <= index < GetInitializerCount()).
func (s *AdvancedSession) GetInitializerName(index int) (string, error) {
	if s.ortSession == nil {
		return "", fmt.Errorf("The session is not initialized")
	}
	var cName *C.char
	status := C.SessionGetInitializerName(s.ortSession, C.size_t(index), &cName)
	if status != nil {
		return "", statusToError(status)
	}
	defer C.FreeWithDefaultORTAllocator(unsafe.Pointer(cName))
	return C.GoString(cName), nil
}

// GetInitializer extracts a constant initializer from the session as a
// *SharedInitializer. The returned value wraps a user-owned, malloc'd copy of
// the weight buffer; the caller owns both the value and the buffer and must
// keep them alive for every session the initializer is shared into, then call
// Destroy() once no session references it any more. Do not call Destroy() while
// any session that received this initializer via AddInitializer is still alive.
func (s *AdvancedSession) GetInitializer(name string) (*SharedInitializer, error) {
	if s.ortSession == nil {
		return nil, fmt.Errorf("The session is not initialized")
	}
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	var out *C.OrtValue
	status := C.SessionGetInitializer(s.ortSession, cName, &out)
	if status != nil {
		return nil, statusToError(status)
	}
	return &SharedInitializer{ortValue: out}, nil
}

// SharedInitializer wraps an OrtValue that holds a constant model weight
// extracted from a session via AdvancedSession.GetInitializer. The underlying
// weight buffer is user-owned (malloc'd by onnxruntime) and must outlive every
// session it is shared into through SessionOptions.AddInitializer. Call
// Destroy() once no session references it any more.
type SharedInitializer struct {
	ortValue *C.OrtValue
	ownsCUDA bool // true when extracted via GetInitializerOnDevice (CUDA device buffer)
}

// GetInternals exposes the underlying OrtValue for use with AddInitializer.
func (v *SharedInitializer) GetInternals() *ValueInternalData {
	return &ValueInternalData{ortValue: v.ortValue}
}

// Destroy releases the OrtValue and frees the user-owned weight buffer. It must
// not be called while any session that received this initializer via
// AddInitializer is still alive. Destroy is safe to call multiple times.
func (v *SharedInitializer) Destroy() error {
	if v.ortValue == nil {
		return nil
	}
	// The OrtValue was created with CreateTensorWithDataAsOrtValue over a
	// user-owned malloc'd buffer (OwnsBuffer == false), so ORT will not free
	// the buffer when the OrtValue is released. Recover the buffer pointer and
	// free it ourselves before releasing the OrtValue.
	if !v.ownsCUDA {
		var data unsafe.Pointer
		if status := C.GetTensorMutableData(v.ortValue, &data); status == nil && data != nil {
			C.free(data)
		} else if status != nil {
			C.ReleaseOrtStatus(status)
		}
	}
	// ownsCUDA values hold a CUDA device buffer allocated by ORT's device
	// allocator and are held process-wide by the weight cache; they are never
	// Destroy'd during normal operation. If forced, ReleaseOrtValue drops the
	// ORT handle but the device buffer stays with the process (freed at exit).
	C.ReleaseOrtValue(v.ortValue)
	v.ortValue = nil
	return nil
}

// DataType returns the element type of the underlying weight tensor.
func (v *SharedInitializer) DataType() C.ONNXTensorElementDataType {
	var info *C.OrtTensorTypeAndShapeInfo
	if status := C.GetTensorTypeAndShape(v.ortValue, &info); status != nil {
		C.ReleaseOrtStatus(status)
		return C.ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED
	}
	defer C.ReleaseTensorTypeAndShapeInfo(info)
	var dt uint32
	C.GetTensorElementType(info, &dt)
	return C.ONNXTensorElementDataType(dt)
}

// GetShape returns the shape of the underlying weight tensor.
func (v *SharedInitializer) GetShape() Shape {
	var info *C.OrtTensorTypeAndShapeInfo
	if status := C.GetTensorTypeAndShape(v.ortValue, &info); status != nil {
		C.ReleaseOrtStatus(status)
		return nil
	}
	defer C.ReleaseTensorTypeAndShapeInfo(info)
	var n C.size_t
	C.GetDimensionsCount(info, &n)
	dims := make([]int64, int(n))
	if n > 0 {
		C.GetDimensions(info, (*C.int64_t)(unsafe.Pointer(&dims[0])), n)
	}
	return Shape(dims)
}

// GetONNXType always returns ONNXTypeTensor for a SharedInitializer.
func (v *SharedInitializer) GetONNXType() ONNXType {
	return ONNXTypeTensor
}

// ZeroContents is a no-op: shared weights must not be mutated, as doing so
// would corrupt every session that references the same buffer.
func (v *SharedInitializer) ZeroContents() {}
