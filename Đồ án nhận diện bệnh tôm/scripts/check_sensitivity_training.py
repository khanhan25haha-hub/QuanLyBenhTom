"""Guard real sensitivity-loss behaviour and missed/false-positive bookkeeping."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrimp_ml import runtime
import torch
from torch import nn
from shrimp_ml.sensitivity import SensitivityLoss, sensitivity_metrics, negative_index


def main():
    classes = ['Disease A', 'Healthy', 'Disease B']
    assert negative_index(classes) == 1
    # Counts include a disease misclassified as another disease, rather than
    # silently treating that as a correct disease identification.
    scores = sensitivity_metrics([[6, 3, 1], [2, 8, 0], [4, 1, 5]], classes)
    assert scores['missed_as_negative'] == 4 and scores['false_alarms'] == 2
    assert scores['positive_detection_recall'] == .8
    assert scores['positive_label_macro_recall'] == .55
    assert scores['negative_specificity'] == .8
    target = torch.tensor([0, 1, 2])
    logits = torch.tensor([[0., 8., -1.], [-1., 0., 8.], [-1., 8., 0.]], requires_grad=True)
    plain = nn.CrossEntropyLoss(label_smoothing=.05)(logits, target)
    zero = SensitivityLoss(classes, 0)(logits, target)
    focused = SensitivityLoss(classes, .25)(logits, target)
    assert torch.allclose(zero, plain) and focused > plain
    focused.backward()
    assert torch.isfinite(logits.grad).all()
    # Gradient descent must reduce the incorrect negative-class logit on
    # positive examples, and increase it on actual negative examples.
    assert logits.grad[0, 1] > 0 and logits.grad[2, 1] > 0 and logits.grad[1, 1] < 0
    extreme = torch.tensor([[1000., -1000., 0.], [-1000., 1000., 0.]], requires_grad=True)
    loss = SensitivityLoss(classes, .25)(extreme, torch.tensor([1, 0]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(extreme.grad).all()
    for invalid in [['Disease'], ['Healthy', 'D4_Healthy']]:
        try:
            negative_index(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Ambiguous or missing negative class accepted')
    assert negative_index(['No_White_Spot_Annotated', 'White_Spot_Annotated']) == 0
    print('PASS: no forced disease labels; separate detection/identification recall and false alarms; zero-focus CE compatibility; finite extreme-logit gradients and correct optimization direction')


if __name__ == '__main__':
    main()
