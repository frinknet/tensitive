package tensor

import (
	"math"
	"testing"
)

func TestMultinomialSampleBasic(t *testing.T) {
	// Deterministic probs: [0.7, 0.3] should mostly pick index 0
	probs := []float32{0.7, 0.3}
	out, err := MultinomialSample(probs, 1000)
	if err != nil {
		t.Fatalf("MultinomialSample: %v", err)
	}
	if len(out) != 1000 {
		t.Fatalf("len(out)=%d, want 1000", len(out))
	}
	for _, v := range out {
		if v < 0 || v > 1 {
			t.Fatalf("out=%d, out of range [0,1]", v)
		}
	}

	// With numSamples=0 should return empty
	out0, err := MultinomialSample(probs, 0)
	if err != nil {
		t.Fatalf("MultinomialSample(0): %v", err)
	}
	if len(out0) != 0 {
		t.Fatalf("len(out0)=%d, want 0", len(out0))
	}
}

func TestMultinomialSampleErrors(t *testing.T) {
	if _, err := MultinomialSample([]float32{}, 5); err == nil {
		t.Fatal("expected error for empty probs")
	}
	if _, err := MultinomialSample([]float32{0.5, -0.5}, 5); err == nil {
		t.Fatal("expected error for negative prob")
	}
	if _, err := MultinomialSample([]float32{0.5, 0.5}, -1); err == nil {
		t.Fatal("expected error for negative numSamples")
	}
}

func TestTopPRoundTrip(t *testing.T) {
	probs := []float32{0.5, 0.2, 0.1, 0.1, 0.05, 0.05}
	out := TopP(probs, 0.8)
	if len(out) != len(probs) {
		t.Fatalf("len(out)=%d, want %d", len(out), len(probs))
	}

	// Entries below top-2 (0.5+0.2=0.7 < 0.8, plus 0.1=0.8) should be kept
	// tokens kept: [0.5, 0.2, 0.1] => cumulative 0.8
	var sum float32
	for _, v := range out {
		sum += v
	}
	if math.Abs(float64(sum-1.0)) > 1e-4 {
		t.Fatalf("TopP sum=%v, want ~1", sum)
	}

	// Zero entries should stay zero
	if out[3] != 0 || out[4] != 0 || out[5] != 0 {
		t.Fatalf("out=%v, expected trailing zeros", out)
	}

	// Kept entries should be preserved proportionally
	if out[0] <= out[1] || out[1] <= out[2] {
		t.Fatalf("out=%v, expected decreasing order", out)
	}
}

func TestTopPDegenerate(t *testing.T) {
	probs := []float32{0.4, 0.3, 0.3}
	// topP=0 means no filtering (degenerate)
	out := TopP(probs, 0)
	for i, v := range out {
		if v != probs[i] {
			t.Fatalf("out[%d]=%v, want %v", i, v, probs[i])
		}
	}
	// topP=1 means keep everything
	out = TopP(probs, 1)
	for i, v := range out {
		if v != probs[i] {
			t.Fatalf("out[%d]=%v, want %v", i, v, probs[i])
		}
	}
}

func TestCTCGreedyDecodeBasic(t *testing.T) {
	// logits [T=3, V=4], blank=0
	// t0: argmax=0(blank) -> skip
	// t1: argmax=2 -> emit 2
	// t2: argmax=2 (repeat) -> skip
	logits := NewOwned([]float32{
		10, 1, 1, 1, // t0: blank wins
		1, 1, 10, 1, // t1: token 2 wins
		1, 1, 10, 1, // t2: token 2 repeats -> skip
	}, []int64{3, 4})

	labels, err := CTCGreedyDecode(logits, 0)
	if err != nil {
		t.Fatalf("CTCGreedyDecode: %v", err)
	}
	if len(labels) != 1 || labels[0] != 2 {
		t.Fatalf("labels=%v, want [2]", labels)
	}
}

func TestCTCGreedyDecodeCollapse(t *testing.T) {
	// blank at end (index 3), sequence: 1,1,2,blank,2 -> collapse to 1,2,2
	logits := NewOwned([]float32{
		1, 10, 1, 1, // t0: token 1
		1, 10, 1, 1, // t1: token 1 repeat -> collapse
		1, 1, 10, 1, // t2: token 2
		1, 1, 1, 10, // t3: blank
		1, 1, 10, 1, // t4: token 2 again
	}, []int64{5, 4})

	labels, err := CTCGreedyDecode(logits, 3)
	if err != nil {
		t.Fatalf("CTCGreedyDecode: %v", err)
	}
	if len(labels) != 3 {
		t.Fatalf("len(labels)=%d, want 3", len(labels))
	}
	if labels[0] != 1 || labels[1] != 2 || labels[2] != 2 {
		t.Fatalf("labels=%v, want [1,2,2]", labels)
	}
}

func TestCTCGreedyDecodeErrors(t *testing.T) {
	if _, err := CTCGreedyDecode(nil, 0); err == nil {
		t.Fatal("expected error for nil logits")
	}
	rank1 := NewOwned([]float32{1, 2, 3}, []int64{3})
	if _, err := CTCGreedyDecode(rank1, 0); err == nil {
		t.Fatal("expected error for rank 1 logits")
	}
	logits := NewOwned([]float32{1, 2}, []int64{1, 2})
	if _, err := CTCGreedyDecode(logits, 5); err == nil {
		t.Fatal("expected error for blank out of range")
	}
}

func TestBeamSearchStepFirst(t *testing.T) {
	probs := NewOwned([]float32{-0.5, -1.0, -2.0}, []int64{1, 3})
	cands, err := BeamSearchStep(probs, 2, nil)
	if err != nil {
		t.Fatalf("BeamSearchStep: %v", err)
	}
	if len(cands) != 2 {
		t.Fatalf("len(cands)=%d, want 2", len(cands))
	}
	// Top 2 should be [0] (-0.5) and [1] (-1.0)
	if len(cands[0].prefix) != 1 || cands[0].prefix[0] != 0 {
		t.Fatalf("cands[0]=%+v, want prefix [0]", cands[0])
	}
	if len(cands[1].prefix) != 1 || cands[1].prefix[0] != 1 {
		t.Fatalf("cands[1]=%+v, want prefix [1]", cands[1])
	}
}

func TestBeamSearchStepExtend(t *testing.T) {
	probs := NewOwned([]float32{-0.1, -0.9}, []int64{1, 2})
	prev := []BeamCandidate{
		{prefix: []int{0}, score: -0.5},
		{prefix: []int{1}, score: -0.3},
	}
	cands, err := BeamSearchStep(probs, 3, prev)
	if err != nil {
		t.Fatalf("BeamSearchStep: %v", err)
	}
	// prev[0] extended: [0,0]=-0.6, [0,1]=-1.4; prev[1] extended: [1,0]=-0.4, [1,1]=-1.2
	// Top 3: [1,0]=-0.4, [0,0]=-0.6, [1,1]=-1.2
	if len(cands) != 3 {
		t.Fatalf("len(cands)=%d, want 3", len(cands))
	}
	if len(cands[0].prefix) != 2 || cands[0].prefix[0] != 1 || cands[0].prefix[1] != 0 {
		t.Fatalf("cands[0]=%+v, want prefix [1,0]", cands[0])
	}
}

func TestBeamSearchStepErrors(t *testing.T) {
	if _, err := BeamSearchStep(nil, 3, nil); err == nil {
		t.Fatal("expected error for nil probs")
	}
	rank1 := NewOwned([]float32{1, 2, 3}, []int64{3})
	if _, err := BeamSearchStep(rank1, 3, nil); err == nil {
		t.Fatal("expected error for rank 1 probs")
	}
	probs := NewOwned([]float32{1, 2}, []int64{1, 2})
	if _, err := BeamSearchStep(probs, 0, nil); err == nil {
		t.Fatal("expected error for beams=0")
	}
}
