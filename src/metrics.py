"""Спамыг эерэг ангилал гэж үнэлнэ."""


def evaluate(actual, predicted):
    """Accuracy, precision, recall, F1, confusion matrix-ийг өөрсдөө тооцно."""
    actual, predicted = list(actual), list(predicted)
    if not actual or len(actual) != len(predicted):
        raise ValueError('Үнэлэх өгөгдөл хоосон эсвэл урт зөрсөн')
    if not set(actual + predicted) <= {'ham', 'spam'}:
        raise ValueError('Зөвхөн ham/spam ангиллыг дэмжинэ')
    tp = sum(a == p == 'spam' for a, p in zip(actual, predicted))
    tn = sum(a == p == 'ham' for a, p in zip(actual, predicted))
    fp = sum(a == 'ham' and p == 'spam' for a, p in zip(actual, predicted))
    fn = sum(a == 'spam' and p == 'ham' for a, p in zip(actual, predicted))
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    return {'n': len(actual), 'accuracy': (tp+tn)/len(actual), 'precision': precision,
            'recall': recall, 'f1': 2*precision*recall/(precision+recall) if precision+recall else 0.0,
            'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}}
