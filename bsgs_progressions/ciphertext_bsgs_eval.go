package bsgsprogressions

import (
	"fmt"
	"sort"

	"github.com/tuneinsight/lattigo/v6/circuits/common/lintrans"
	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring/ringqp"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"github.com/tuneinsight/lattigo/v6/utils"
)

// BuildScaledAPIndexMap computes the scaled BSGS index map for an arithmetic progression of
// diagonals d(t)=k*t with t in [low, high] (inclusive).
//
// It returns:
//   - index: map[jScaled][]iScaled (outer giant-step keys to inner baby-step keys)
//   - rotN1Scaled: distinct scaled giant-step rotations
//   - rotN2Scaled: distinct scaled baby-step rotations (pre-rotations)
func BuildScaledAPIndexMap(slots, low, high, k, n1Unit int) (index map[int][]int, rotN1Scaled, rotN2Scaled []int) {
	index = make(map[int][]int)
	seenInner := make(map[[2]int]bool)
	seenN1 := make(map[int]bool)
	seenN2 := make(map[int]bool)

	for t := low; t <= high; t++ {
		rotUnit := ToSlotIndex(t, slots)
		idxN1, idxN2 := BSGSDecompose(rotUnit, slots, n1Unit)

		jScaled := ToSlotIndex(k*idxN1, slots)
		iScaled := ToSlotIndex(k*idxN2, slots)

		key := [2]int{jScaled, iScaled}
		if !seenInner[key] {
			index[jScaled] = append(index[jScaled], iScaled)
			seenInner[key] = true
		}
		seenN1[jScaled] = true
		seenN2[iScaled] = true
	}

	for j := range index {
		sort.Ints(index[j])
	}
	for j := range seenN1 {
		rotN1Scaled = append(rotN1Scaled, j)
	}
	for i := range seenN2 {
		rotN2Scaled = append(rotN2Scaled, i)
	}
	sort.Ints(rotN1Scaled)
	sort.Ints(rotN2Scaled)
	return
}

// EvalScaledBSGSDiagonalAP evaluates a diagonal linear transform whose non-zero diagonals form
// an arithmetic progression d(t)=k*t for t in [low, high], using scaled BSGS bookkeeping.
//
// This is extracted from ciphertext_bsgs_test.go so it can be reused by other packages.
func EvalScaledBSGSDiagonalAP(
	eval *ckks.Evaluator,
	pool *rlwe.BufferPool,
	ctIn *rlwe.Ciphertext,
	matrix lintrans.LinearTransformation,
	ctInPreRot map[int]*rlwe.Element[ringqp.Poly],
	index map[int][]int,
	slots int,
	opOut *rlwe.Ciphertext,
) (err error) {
	// Copied (with export) from ciphertext_bsgs_test.go:evalScaledBSGSDiagonalAP
	params := eval.GetRLWEParameters()

	*opOut.MetaData = *ctIn.MetaData
	opOut.Scale = opOut.Scale.Mul(matrix.Scale)

	levelQ := utils.Min(opOut.Level(), utils.Min(ctIn.Level(), matrix.LevelQ))
	levelP := matrix.LevelP

	ringQP := params.RingQP().AtLevel(levelQ, levelP)
	poolQP := pool.AtLevel(levelQ, levelP)
	ringQ := ringQP.RingQ
	ringP := ringQP.RingP

	buffQP1 := poolQP.GetBuffPolyQP()
	defer poolQP.RecycleBuffPolyQP(buffQP1)
	buffQP2 := poolQP.GetBuffPolyQP()
	defer poolQP.RecycleBuffPolyQP(buffQP2)
	buffQP3 := poolQP.GetBuffPolyQP()
	defer poolQP.RecycleBuffPolyQP(buffQP3)
	buffQP4 := poolQP.GetBuffPolyQP()
	defer poolQP.RecycleBuffPolyQP(buffQP4)
	buffP1 := poolQP.PoolP.GetBuffPoly()
	defer poolQP.PoolP.RecycleBuffPoly(buffP1)
	buffP2 := poolQP.PoolP.GetBuffPoly()
	defer poolQP.PoolP.RecycleBuffPoly(buffP2)
	buffCt := pool.GetBuffCt(1, ringQ.Level())
	defer pool.RecycleBuffCt(buffCt)

	opOut.Resize(opOut.Degree(), levelQ)

	QiOverF := params.QiOverflowMargin(levelQ) >> 1
	PiOverF := params.PiOverflowMargin(levelP) >> 1

	// Accumulators: inner loop
	tmp0QP := (*buffQP1)
	tmp1QP := (*buffQP2)

	// Accumulators: outer loop
	cQP := &rlwe.Element[ringqp.Poly]{}
	cQP.Value = []ringqp.Poly{*buffQP3, *buffQP4}
	cQP.MetaData = &rlwe.MetaData{}
	cQP.IsNTT = true

	// Result in QP
	c0OutQP := ringqp.Poly{Q: opOut.Value[0], P: *buffP1}
	c1OutQP := ringqp.Poly{Q: opOut.Value[1], P: *buffP2}

	buffCt.Value[0].CopyLvl(levelQ, ctIn.Value[0])
	buffCt.Value[1].CopyLvl(levelQ, ctIn.Value[1])
	ctInTmp0, ctInTmp1 := buffCt.Value[0], buffCt.Value[1]

	ringQ.MulScalarBigint(ctInTmp0, ringP.ModulusAtLevel[levelP], ctInTmp0) // P*c0
	ringQ.MulScalarBigint(ctInTmp1, ringP.ModulusAtLevel[levelP], ctInTmp1) // P*c1

	keys := utils.GetSortedKeys(index)

	// OUTER LOOP
	var cnt0 int
	for _, j := range keys {

		// INNER LOOP
		var cnt1 int
		for _, i := range index[j] {

			ptKey := (j + i) & (slots - 1)
			pt := matrix.Vec[ptKey]
			ct := ctInPreRot[i]

			if i == 0 {
				// keyswitch(c1_Q) = (d0_QP, d1_QP)
				if cnt1 == 0 {
					ringQ.MulCoeffsMontgomeryLazy(pt.Q, ctInTmp0, tmp0QP.Q)
					ringQ.MulCoeffsMontgomeryLazy(pt.Q, ctInTmp1, tmp1QP.Q)
					tmp0QP.P.Zero()
					tmp1QP.P.Zero()
				} else {
					ringQ.MulCoeffsMontgomeryLazyThenAddLazy(pt.Q, ctInTmp0, tmp0QP.Q)
					ringQ.MulCoeffsMontgomeryLazyThenAddLazy(pt.Q, ctInTmp1, tmp1QP.Q)
				}
			} else {
				// keyswitch(c1_Q) = (d0_QP, d1_QP)
				if cnt1 == 0 {
					ringQP.MulCoeffsMontgomeryLazy(pt, ct.Value[0], tmp0QP)
					ringQP.MulCoeffsMontgomeryLazy(pt, ct.Value[1], tmp1QP)
				} else {
					ringQP.MulCoeffsMontgomeryLazyThenAddLazy(pt, ct.Value[0], tmp0QP)
					ringQP.MulCoeffsMontgomeryLazyThenAddLazy(pt, ct.Value[1], tmp1QP)
				}
			}

			if cnt1%QiOverF == QiOverF-1 {
				ringQ.Reduce(tmp0QP.Q, tmp0QP.Q)
				ringQ.Reduce(tmp1QP.Q, tmp1QP.Q)
			}

			if cnt1%PiOverF == PiOverF-1 {
				ringP.Reduce(tmp0QP.P, tmp0QP.P)
				ringP.Reduce(tmp1QP.P, tmp1QP.P)
			}

			cnt1++
		}

		if cnt1%QiOverF != 0 {
			ringQ.Reduce(tmp0QP.Q, tmp0QP.Q)
			ringQ.Reduce(tmp1QP.Q, tmp1QP.Q)
		}

		if cnt1%PiOverF != 0 {
			ringP.Reduce(tmp0QP.P, tmp0QP.P)
			ringP.Reduce(tmp1QP.P, tmp1QP.P)
		}

		// Outer rotation by jScaled
		if j != 0 {
			// Hoisting of the ModDown of sum(sum(phi(d1) * plaintext))
			eval.ModDownQPtoQNTT(levelQ, levelP, tmp1QP.Q, tmp1QP.P, tmp1QP.Q)

			galEl := params.GaloisElement(j)

			var evk *rlwe.GaloisKey
			if evk, err = eval.CheckAndGetGaloisKey(galEl); err != nil {
				return fmt.Errorf("eval.CheckAndGetGaloisKey(%d): CheckAndGetGaloisKey: %w", galEl, err)
			}

			if evk.LevelP() != levelP {
				return fmt.Errorf("LinearTransformation.LevelP = %d != GaloiKey[%d].LevelP() = %d", levelP, galEl, evk.LevelP())
			}

			rotIndex := eval.AutomorphismIndex(galEl)

			if err = eval.GadgetProductLazy(levelQ, tmp1QP.Q, &evk.GadgetCiphertext, cQP); err != nil {
				return fmt.Errorf("eval.GadgetProductLazy: %w", err)
			}

			ringQP.Add(cQP.Value[0], tmp0QP, cQP.Value[0])

			// Outer loop rotations
			if cnt0 == 0 {
				ringQP.AutomorphismNTTWithIndex(cQP.Value[0], rotIndex, c0OutQP)
				ringQP.AutomorphismNTTWithIndex(cQP.Value[1], rotIndex, c1OutQP)
			} else {
				ringQP.AutomorphismNTTWithIndexThenAddLazy(cQP.Value[0], rotIndex, c0OutQP)
				ringQP.AutomorphismNTTWithIndexThenAddLazy(cQP.Value[1], rotIndex, c1OutQP)
			}
		} else {
			// Else directly adds on ((cQP.Value[0].Q, cQP.Value[0].P), ...)
			if cnt0 == 0 {
				c0OutQP.CopyLvl(levelQ, levelP, tmp0QP)
				c1OutQP.CopyLvl(levelQ, levelP, tmp1QP)
			} else {
				ringQP.AddLazy(c0OutQP, tmp0QP, c0OutQP)
				ringQP.AddLazy(c1OutQP, tmp1QP, c1OutQP)
			}
		}

		if cnt0%QiOverF == QiOverF-1 {
			ringQ.Reduce(opOut.Value[0], opOut.Value[0])
			ringQ.Reduce(opOut.Value[1], opOut.Value[1])
		}

		if cnt0%PiOverF == PiOverF-1 {
			ringP.Reduce(c0OutQP.P, c0OutQP.P)
			ringP.Reduce(c1OutQP.P, c1OutQP.P)
		}

		cnt0++
	}

	if cnt0%QiOverF != 0 {
		ringQ.Reduce(opOut.Value[0], opOut.Value[0])
		ringQ.Reduce(opOut.Value[1], opOut.Value[1])
	}

	if cnt0%PiOverF != 0 {
		ringP.Reduce(c0OutQP.P, c0OutQP.P)
		ringP.Reduce(c1OutQP.P, c1OutQP.P)
	}

	eval.ModDownQPtoQNTT(levelQ, levelP, opOut.Value[0], c0OutQP.P, opOut.Value[0]) // sum(phi(c0 * P + d0_QP))/P
	eval.ModDownQPtoQNTT(levelQ, levelP, opOut.Value[1], c1OutQP.P, opOut.Value[1]) // sum(phi(d1_QP))/P

	return nil
}
