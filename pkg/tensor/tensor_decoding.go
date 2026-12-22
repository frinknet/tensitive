package tensor

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// ---------- MultinomialSample ----------

// MultinomialSample samples numSamples indices from a categorical distribution
// defined by probs (must sum to 1, all non-negative).
// Returns []int indices with replacement.
func MultinomialSample(probs []float32, numSamples int) ([]int, error) {
	if numSamples < 0 {
		return nil, fmt.Errorf("tensor: multinomial sample numSamples must be non-negative, got %d", numSamples)
	}
	if len(probs) == 0 {
		return nil, errors.New("tensor: multinomial sample requires non-empty probs")
	}

	// Build CDF
	cdf := make([]float32, len(probs))
	var sum float32
	for i, p := range probs {
		if p < 0 {
			return nil, fmt.Errorf("tensor: multinomial sample probs[%d] negative: %v", i, p)
		}
		sum += p
		cdf[i] = sum
	}
	if sum <= 0 {
		return nil, errors.New("tensor: multinomial sample probs sum must be positive")
	}
	// Normalize CDF to [0,1]
	for i := range cdf {
		cdf[i] /= sum
	}

	out := make([]int, numSamples)
	for i := 0; i < numSamples; i++ {
		u := randFloat()
		// Binary search in CDF
		idx := sort.Search(len(cdf), func(j int) bool { return cdf[j] > u })
		if idx >= len(cdf) {
			idx = len(cdf) - 1
		}
		out[i] = idx
	}
	return out, nil
}

// randFloat returns a pseudo-random float32 in [0, 1).
// Uses a deterministic LCG seeded from a thread-local counter for simplicity;
// callers needing true randomness should use math/rand.
var randCounter uint32 = 0x9E3779B9

func randFloat() float32 {
	randCounter = randCounter*1664525 + 1013904223
	return float32((randCounter >> 8) & 0xFFFFFF) / float32(1<<24)
}

// ---------- TopP ----------

// TopP applies nucleus sampling mask to probs: keep the smallest set of tokens
// whose cumulative probability >= topP, zero out the rest, and renormalize.
// probs is any shape; works element-wise on the last dimension (vocab).
// Returns a new []float32 with the same length as probs where non-top-p entries
// are zero and remaining entries are renormalized to sum to 1.
func TopP(probs []float32, topP float32) []float32 {
	if topP <= 0 || topP >= 1 {
		// Degenerate: return a copy unchanged (caller should handle)
		out := make([]float32, len(probs))
		copy(out, probs)
		return out
	}

	out := make([]float32, len(probs))
	copy(out, probs)

	// Sort indices by probability descending
	idx := make([]int, len(probs))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool { return probs[idx[i]] > probs[idx[j]] })

	// Find cutoff where cumulative >= topP
	var cum float32
	cutoff := -1
	for i, idxi := range idx {
		cum += probs[idxi]
		if cum >= topP {
			cutoff = i // inclusive up to this index
			break
		}
	}
	if cutoff < 0 {
		cutoff = len(idx) - 1
	}

	// Zero out beyond cutoff
	keep := make(map[int]bool)
	for i := 0; i <= cutoff; i++ {
		keep[idx[i]] = true
	}
	var sum float32
	for i, p := range probs {
		if keep[i] {
			out[i] = p
			sum += p
		} else {
			out[i] = 0
		}
	}

	// Renormalize
	if sum > 0 {
		inv := 1 / sum
		for i := range out {
			if keep[i] {
				out[i] *= inv
			}
		}
	}
	return out
}

// ---------- CTCGreedyDecode ----------

// CTCGreedyDecode performs greedy decoding over logits for Connectionist
// Temporal Classification.
// logits is [T, V] where T is time steps and V is vocab size including blank.
// blank is the index of the blank token.
// Returns the decoded label sequence (blank removed, consecutive duplicates
// collapsed) as []int.
func CTCGreedyDecode(logits *Tensor, blank int) ([]int, error) {
	if logits == nil {
		return nil, errors.New("tensor: ctc greedy decode requires non-nil logits")
	}
	if logits.Rank() != 2 {
		return nil, fmt.Errorf("tensor: ctc greedy decode requires rank 2 logits [T,V], got rank %d", logits.Rank())
	}

	T := int(logits.shape[0])
	V := int(logits.shape[1])

	if blank < 0 || blank >= V {
		return nil, fmt.Errorf("tensor: ctc greedy decode blank %d out of range [0,%d)", blank, V)
	}

	var labels []int
	prev := -1
	for t := 0; t < T; t++ {
		base := t * V
		best := 0
		bestVal := logits.RawData()[base]
		for v := 1; v < V; v++ {
			if logits.RawData()[base+v] > bestVal {
				bestVal = logits.RawData()[base+v]
				best = v
			}
		}
		if best != blank && best != prev {
			labels = append(labels, best)
		}
		prev = best
	}
	return labels, nil
}

// ---------- BeamSearchStep ----------

// BeamCandidate holds a prefix sequence and its cumulative log-probability.
type BeamCandidate struct {
	prefix []int
	score  float32
}

// BeamSearchStep performs one step of beam search decoding.
// probs is [B, V] batched log-probabilities (already log-normalized).
// beams is the beam width.
// prev is the previous step's candidates (nil for first step).
// Returns the new top `beams` candidates sorted by score descending.
func BeamSearchStep(probs *Tensor, beams int, prev []BeamCandidate) ([]BeamCandidate, error) {
	if probs == nil {
		return nil, errors.New("tensor: beam search step requires non-nil probs")
	}
	if probs.Rank() != 2 {
		return nil, fmt.Errorf("tensor: beam search step requires rank 2 probs [B,V], got rank %d", probs.Rank())
	}
	if beams <= 0 {
		return nil, fmt.Errorf("tensor: beam search step beams must be positive, got %d", beams)
	}

	B := int(probs.shape[0])
	V := int(probs.shape[1])

	var candidates []BeamCandidate
	if prev == nil || len(prev) == 0 {
		// First step: batch dim is ignored, treat as single sequence
		for v := 0; v < V; v++ {
			candidates = append(candidates, BeamCandidate{
				prefix: []int{v},
				score:  probs.RawData()[v],
			})
		}
	} else {
		// Extend each previous candidate with each vocab token
		for _, cand := range prev {
			for v := 0; v < V; v++ {
				newPrefix := make([]int, len(cand.prefix))
				copy(newPrefix, cand.prefix)
				newPrefix = append(newPrefix, v)
				candidates = append(candidates, BeamCandidate{
					prefix: newPrefix,
					score:  cand.score + probs.RawData()[v],
				})
			}
		}
	}

	// Sort descending by score
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })

	// Keep top beams
	if len(candidates) > beams {
		candidates = candidates[:beams]
	}
	return candidates, nil
}
