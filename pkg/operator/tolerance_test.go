package operator

import "testing"

func TestKernelTolerances(t *testing.T) {
	cases := map[string]struct {
		wantAbs, wantRel float64
	}{
		"mlp_int8":     {1e-2, 1e-2},
		"mlp_int4":     {2e-2, 2e-2},
		"conv1d_int8":  {1e-2, 1e-2},
		"conv1d_int4":  {2e-2, 2e-2},
		"attention":    {2e-4, 2e-4},
		"rope":         {2e-4, 2e-4},
	}

	for name, c := range cases {
		tol, err := KernelTolerance(name)
		if err != nil {
			t.Fatalf("KernelTolerance(%q): %v", name, err)
		}
		if tol.Abs != c.wantAbs || tol.Rel != c.wantRel {
			t.Fatalf("KernelTolerance(%q): got %+v want abs=%v rel=%v", name, tol, c.wantAbs, c.wantRel)
		}
	}

	if _, err := KernelTolerance("nonexistent"); err == nil {
		t.Fatal("expected error for unknown kernel")
	}
}
