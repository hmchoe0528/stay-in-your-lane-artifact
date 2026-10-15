package packed

import (
	"fmt"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
)

// LazyFlatten runs the six steps above on a ciphertext at level >= l_{N<-n}.
func (rf *Refresher) LazyFlatten(ctIn *rlwe.Ciphertext) (*rlwe.Ciphertext, error) {
	eval := rf.S.Eval
	if ctIn.Level() < rf.DownLevels() {
		return nil, fmt.Errorf("packed: LazyFlatten needs level >= %d, got %d", rf.DownLevels(), ctIn.Level())
	}
	ct := ctIn.CopyNew()
	eval.DropLevel(ct, ct.Level()-rf.DownLevels())
	vDown, err := rf.VDownFor(ct.Scale)
	if err != nil {
		return nil, err
	}
	if err := vDown.Evaluate(eval, rf.pool, ct, ct); err != nil {
		return nil, err
	}
	if err := rf.KeySwitchToSparse(ct); err != nil {
		return nil, err
	}
	rf.ModRaise(ct, rf.Lc)
	if err := rf.KeySwitchFromSparse(ct); err != nil {
		return nil, err
	}
	if err := rf.VUp.Evaluate(eval, rf.pool, ct, ct); err != nil {
		return nil, err
	}
	ct.Scale = rlwe.NewScale(rf.S.Delta)
	return ct, nil
}
