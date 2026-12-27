import gc
import json
import math
import os
import random
import tempfile
import weakref

from engine import tensor, concat, cosine_similarity, einsum, gradcheck, no_grad, is_grad_enabled, one_hot, stack, where
from nn import MLP, avg_pool2d, batch_norm, conv2d, dropout, embedding, flatten, group_norm, gru_cell, layer_norm, linear, lstm_cell, max_pool2d, module, multi_head_attention, rms_norm, rnn_cell, sequential, swiglu, transformer_block
from nn import xavier_uniform, xavier_normal, kaiming_uniform, kaiming_normal, scaled_dot_product_attention, sample, sinusoidal_positions, rotary_embedding
from optim import SGD, Adagrad, RMSprop, Adam, AdamW, Lion, EMA, clip_grad_norm, StepLR, CosineAnnealingLR, LinearWarmup, ReduceLROnPlateau
from data import batches, bpe


def close(a, b, rel=1e-9, abs_tol=1e-12):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def raises(fn, error):
    try:
        fn()
    except error:
        return True
    return False


def raises_with(fn, error, text):
    # like raises, but the message has to contain text, so an error from some op
    # further in doesn't count
    try:
        fn()
    except error as e:
        return text in str(e)
    return False


def ref_sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    return math.exp(x) / (1 + math.exp(x))


def test_exp_matches_math():
    for x in [-700, -50, -10, -5, -1, -1e-3, 0, 1e-3, 1, 5, 10, 50, 700]:
        assert close(tensor._taylor_exp(x), math.exp(x)), x
    assert tensor._taylor_exp(1000) == float('inf')
    assert tensor._taylor_exp(-1000) == 0.0


def test_log_matches_math():
    for x in [1e-300, 1e-8, 1e-4, 0.01, 0.5, 1.0, 2.0, 100.0, 1e4, 1e300]:
        assert close(tensor._taylor_log(x), math.log(x)), x


def rand_tensor(rows, cols):
    return tensor([[random.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)])


def test_core_op_grads():
    random.seed(1)
    x, w, b, y = rand_tensor(4, 3), rand_tensor(3, 2), rand_tensor(1, 2), rand_tensor(4, 2)
    gradcheck(lambda x, w, b: (x @ w + b).mse_loss(y), x, w, b)

    a = rand_tensor(3, 3)
    gradcheck(lambda a: ((a.relu() + a.leaky_relu()) ** 2).mean(), a)
    gradcheck(lambda a: (a * a + a).sum(), a)
    gradcheck(lambda a: (a.exp() + (a * a + 1.0).log()).sum(), a)
    gradcheck(lambda a: a.std() + (a / (a * a + 1.0)).sum(), a)


def test_mlp_grads():
    random.seed(2)
    model = MLP([3, 4, 4, 1], activation_fns=[lambda x: x.tanh(), lambda x: x.gelu()])
    x, y = rand_tensor(4, 3), rand_tensor(4, 1)
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())


def test_sigmoid_and_tanh_values():
    for x in [-1000.0, -20.0, -1.0, 0.0, 1.0, 20.0, 1000.0]:
        assert close(tensor([x]).sigmoid().data[0], ref_sigmoid(x)), x
        assert close(tensor([x]).tanh().data[0], math.tanh(x)), x


def test_sigmoid_and_tanh_grads():
    x = tensor([-3.0, -0.5, 0.0, 0.7, 4.0])
    gradcheck(lambda a: (a.sigmoid() + a.tanh()).sum(), x)

    big = tensor([-1000.0, 1000.0])
    (big.sigmoid() + big.tanh()).sum().backward()
    assert big.grad == [0.0, 0.0]


def test_sin_and_cos():
    xs = [0.0, 0.5, -0.5, 1.0, 3.0, -3.0, 2 * math.pi, 7.0, -12.5, 100.0, -1000.0]
    x = tensor(xs)
    assert all(close(a, math.sin(v), abs_tol=1e-12) for a, v in zip(x.sin().data, xs))
    assert all(close(a, math.cos(v), abs_tol=1e-12) for a, v in zip(x.cos().data, xs))
    assert x.cos().data[0] == 1.0 and x.sin().shape == x.cos().shape == (11,)

    # sin^2 + cos^2 = 1, sin is odd and cos is even, and both repeat every 2 pi
    random.seed(27)
    x = rand_shape(3, 4, low=-10, high=10)
    s, c = x.sin(), x.cos()
    assert all(close(a * a + b * b, 1.0) for a, b in zip(s.data, c.data))
    assert all(close(a, -b, abs_tol=1e-12) for a, b in zip((-x).sin().data, s.data))
    assert all(close(a, b, abs_tol=1e-12) for a, b in zip((-x).cos().data, c.data))
    assert all(close(a, b, abs_tol=1e-12) for a, b in zip((x + 2 * math.pi).sin().data, s.data))

    # the grad of sin is cos, and the grad of cos is -sin
    x.sin().sum().backward()
    assert all(close(g, math.cos(v), abs_tol=1e-12) for g, v in zip(x.grad, x.data))
    x.grad = [0.0] * 12
    x.cos().sum().backward()
    assert all(close(g, -math.sin(v), abs_tol=1e-12) for g, v in zip(x.grad, x.data))

    r = rand_shape(3, 4)
    gradcheck(lambda a: (a.sin() * r).sum(), x)
    gradcheck(lambda a: (a.cos() * r).sum(), x)
    gradcheck(lambda a: (a.sin() * a.cos() + a.cos().sin()).sum(), x)

    # the position table is built from the same series
    w = [1 / 10000 ** (2 * i / 8) for i in range(4)]
    angles = tensor([[p * wi for wi in w] for p in range(10)])
    pe = sinusoidal_positions(10, 8)
    assert pe.data[0::2] == angles.sin().data and pe.data[1::2] == angles.cos().data


def test_gelu():
    k = math.sqrt(2 / math.pi)
    for x in [-10.0, -3.0, -1.0, 0.0, 0.5, 1.0, 3.0, 10.0]:
        out = tensor([x]).gelu().data[0]
        assert close(out, 0.5 * x * (1 + math.tanh(k * (x + 0.044715 * x ** 3)))), x
        # the tanh form stays close to the exact erf form
        assert abs(out - 0.5 * x * (1 + math.erf(x / math.sqrt(2)))) < 1e-3, x
    gradcheck(lambda a: a.gelu().sum(), tensor([-3.0, -1.0, -0.2, 0.0, 0.4, 1.5, 3.0]))


def test_silu():
    points = [-1000.0, -20.0, -3.0, -1.0, -0.2, 0.0, 0.5, 1.0, 3.0, 20.0, 1000.0]
    for x in points:
        assert close(tensor([x]).silu().data[0], x * ref_sigmoid(x)), x

    # grads against s * (1 + x * (1 - s)) worked out with math, and against finite differences
    a = tensor(points)
    weights = [0.5 * k - 2.0 for k in range(len(points))]
    (a.silu() * tensor(weights)).sum().backward()
    for x, w, g in zip(points, weights, a.grad):
        s = ref_sigmoid(x)
        assert close(g, w * s * (1 + x * (1 - s))), x
    assert a.grad[0] == 0.0 and a.grad[-1] == weights[-1]
    gradcheck(lambda a: (a.silu() * tensor(weights[1:-1])).sum(), tensor(points[1:-1]))
    # a is used twice here, so the grads from both uses have to add up
    gradcheck(lambda a: (a.silu() * a).sum(), tensor(points[1:-1]))

    # the dip: the lowest value is about -0.278, near x = -1.278, where the slope is 0
    dip = tensor([-1.2784645])
    assert close(dip.silu().data[0], -0.2784645, rel=1e-6)
    dip.silu().backward()
    assert abs(dip.grad[0]) < 1e-6

    random.seed(3)
    model = MLP([3, 5, 2], activation_fns=[lambda x: x.silu()])
    x, y = rand_tensor(4, 3), rand_tensor(4, 2)
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())


def test_softplus():
    # math's log1p and exp, written the same stable way
    def ref(x):
        return max(x, 0.0) + math.log1p(math.exp(-abs(x)))

    points = [-1000.0, -40.0, -20.0, -3.0, -1.0, -0.2, 0.0, 0.5, 1.0, 3.0, 20.0, 40.0, 1000.0]
    for x in points:
        assert close(tensor([x]).softplus().data[0], ref(x), rel=1e-12, abs_tol=0.0), x
    assert close(tensor([0.0]).softplus().data[0], math.log(2.0), rel=1e-15)
    # far below 0 it's exp(x), which 1 + exp(x) would round away
    assert close(tensor([-40.0]).softplus().data[0], math.exp(-40.0), rel=1e-12, abs_tol=0.0)
    assert tensor([-1000.0]).softplus().data[0] == 0.0
    assert tensor([1000.0]).softplus().data[0] == 1000.0
    # softplus(x) - softplus(-x) = x, and it's above relu by at most log(2) (at 40 it's
    # 40 + 4e-18, which is 40 as a float, so not strictly above)
    for x in points[1:-1]:
        a, b = tensor([x]).softplus().data[0], tensor([-x]).softplus().data[0]
        assert close(a - b, x, rel=1e-12, abs_tol=1e-12), x
        assert max(x, 0.0) <= a <= max(x, 0.0) + math.log(2.0) + 1e-15, x

    # grads are sigmoid(x), against math and finite differences
    a = tensor(points)
    weights = [0.5 * k - 2.0 for k in range(len(points))]
    (a.softplus() * tensor(weights)).sum().backward()
    for x, w, g in zip(points, weights, a.grad):
        assert close(g, w * ref_sigmoid(x)), x
    assert a.grad[0] == 0.0 and a.grad[-1] == weights[-1]
    gradcheck(lambda a: (a.softplus() * tensor(weights[1:-1])).sum(), tensor(points[1:-1]))
    gradcheck(lambda a: (a.softplus() * a).sum(), tensor(points[2:-2]))

    random.seed(4)
    model = MLP([3, 5, 2], activation_fns=[lambda x: x.softplus()])
    x, y = rand_tensor(4, 3), rand_tensor(4, 2)
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())


def test_softmax_per_row():
    logits = [[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0]]
    out = tensor(logits).softmax()
    for r, row in enumerate(logits):
        m = max(row)
        denom = sum(math.exp(v - m) for v in row)
        for j, v in enumerate(row):
            assert close(out.data[r * 3 + j], math.exp(v - m) / denom), (r, j)

    weights = tensor([[0.3, -1.0, 2.0], [1.5, 0.2, -0.7]])
    x = tensor([[0.5, -0.3, 0.1], [2.0, 1.0, -1.0]])
    gradcheck(lambda a: (a.softmax() * weights).sum(), x)


def ref_cross_entropy(logits, targets):
    total = 0.0
    for row, t in zip(logits, targets):
        m = max(row)
        log_sum_exp = m + math.log(sum(math.exp(v - m) for v in row))
        total -= sum(tj * (v - log_sum_exp) for v, tj in zip(row, t))
    return total / len(logits)


def test_cross_entropy_values():
    # confidently wrong prediction
    loss = tensor([0.0, 12.0]).cross_entropy_loss(tensor([1.0, 0.0])).data[0]
    assert close(loss, ref_cross_entropy([[0.0, 12.0]], [[1.0, 0.0]]))

    logits = [[5.0, 0.0], [5.0, 0.0], [-2.0, 40.0]]
    targets = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    loss = tensor(logits).cross_entropy_loss(tensor(targets)).data[0]
    assert close(loss, ref_cross_entropy(logits, targets))


def test_cross_entropy_grads():
    targets = tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    x = tensor([[0.3, -0.2, 0.5], [2.0, 0.1, -1.0]])
    gradcheck(lambda a: a.cross_entropy_loss(targets), x)


def test_eval_turns_off_dropout():
    random.seed(0)
    model = MLP([3, 4, 4, 1], dropout_p=0.5)
    x = tensor([[1.0, 2.0, 3.0]])

    model.eval()
    assert model(x).data == model(x).data

    model.train()
    outputs = {tuple(model(x).data) for _ in range(20)}
    assert len(outputs) > 1


def test_dropout_graph_node():
    x = tensor([[1.0, 2.0, 3.0]])
    out = dropout(p=0.5)(x)
    assert out._op == 'dropout'
    assert x in out._prev
    assert all(child._op == '' for child in out._prev)


def test_linear_init_scales_with_fan_in():
    random.seed(0)
    layer = linear(400, 10)
    assert max(abs(w) for w in layer.w.data) <= 400 ** -0.5


def test_matmul_operator():
    a = tensor([[1.0, 2.0], [3.0, 4.0]])
    b = tensor([[5.0], [6.0]])
    assert (a @ b).data == [17.0, 39.0]
    assert (a @ b).shape == (2, 1)


def test_broadcast_either_side():
    m = tensor([[1.0, 2.0], [3.0, 4.0]])
    assert (tensor(2.0) + m).data == (m + tensor(2.0)).data == [3.0, 4.0, 5.0, 6.0]
    assert (tensor([[10.0, 20.0]]) * m).data == [10.0, 40.0, 30.0, 80.0]

    s = tensor(3.0)
    row = tensor([[1.0, -2.0]])
    x = tensor([[0.5, 1.0], [-1.0, 2.0]])
    gradcheck(lambda a, b, c: ((a + c) * (b * c)).sum(), s, row, x)


def test_invalid_log_and_pow_inputs_raise():
    assert raises(lambda: tensor([-1.0]).log(), ValueError)
    assert raises(lambda: tensor([-4.0]) ** 0.5, ValueError)
    assert (tensor([-2.0]) ** 3).data == [-8.0]
    assert close(tensor([0.0]).log().data[0], math.log(1e-8))



def test_tensor_input_checks():
    m = tensor([[1.0, 2.0], [3.0, 4.0]])
    assert raises(lambda: tensor([1.0, 2.0, 3.0], shape=(2, 2)), ValueError)
    assert raises(lambda: tensor([1.0, [2.0, 3.0]]), ValueError)
    assert raises(lambda: m.get_element(0, 3), IndexError)
    assert raises(lambda: m.get_element(1), IndexError)
    assert m.get_element(1, 0) == 3.0
    assert tensor([1.0, 2.0], shape=[2]).shape == (2,)


def test_std_of_constant_has_zero_grad():
    x = tensor([2.0, 2.0, 2.0])
    out = x.std()
    out.backward()
    assert out.data == [0.0]
    assert x.grad == [0.0, 0.0, 0.0]


def test_backward_on_deep_graph():
    x = tensor([1.0])
    y = x
    for _ in range(5000):
        y = y * 1.0 + 0.0
    y.backward()
    assert x.grad == [1.0]


def test_sgd_training_step():
    random.seed(3)
    model = MLP([2, 3, 1])
    opt = SGD(model.parameters(), lr=0.1)
    x, y = tensor([[1.0, 2.0]]), tensor([[0.5]])
    losses = []
    for _ in range(20):
        loss = model(x).mse_loss(y)
        opt.zero_grad()
        assert all(g == 0.0 for p in model.parameters() for g in p.grad)
        loss.backward()
        opt.step()
        losses.append(loss.data[0])
    assert losses[-1] < losses[0]


def test_mlp_and_dropout_argument_checks():
    relu = lambda x: x.relu()
    assert raises(lambda: MLP([3, 4, 4, 1], activation_fns=[relu]), ValueError)
    assert raises(lambda: MLP([3, 4, 4, 1], dropout_p=[0.2]), ValueError)
    assert raises(lambda: dropout(p=1.0), ValueError)


def test_mlp_output_activation():
    random.seed(4)
    model = MLP([2, 3, 1], activation_fns=[lambda x: x.relu(), lambda x: x.tanh()])
    x = tensor([[0.5, -1.0]])
    expected = model.layers[1](model.layers[0](x).relu()).tanh()
    assert model(x).data == expected.data



def test_gradcheck_catches_wrong_backward():
    def bad_square(a):
        out = tensor([v * v for v in a.data], shape=a.shape, children=(a,), op='bad_square')

        def _backward():
            for i in range(len(a.data)):
                a.grad[i] += a.data[i] * out.grad[i]  # should be 2 * a.data[i]

        out._backward = _backward
        return out.sum()

    x = tensor([1.0, 2.0, -3.0])
    assert raises(lambda: gradcheck(bad_square, x), ValueError)
    assert gradcheck(lambda a: (a * a).sum(), x)
    assert raises(lambda: gradcheck(lambda a: a * a, x), ValueError)



def test_reshape():
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = a.reshape(3, 2)
    assert b.shape == (3, 2) and b.data == a.data
    assert b.get_element(2, 1) == 6.0
    assert a.shape == (2, 3)

    assert a.reshape(-1).shape == (6,)
    assert a.reshape(3, -1).shape == (3, 2)
    assert a.reshape((1, -1)).shape == (1, 6)
    assert tensor([5.0]).reshape(()).shape == ()

    assert raises(lambda: a.reshape(4, 2), ValueError)
    assert raises(lambda: a.reshape(-1, -1), ValueError)
    assert raises(lambda: a.reshape(5, -1), ValueError)
    assert raises(lambda: a.reshape(-2, -3), ValueError)

    # distinct weights, so a gradient landing in the wrong position would show up
    w = tensor([[1.0], [-2.0]])
    weights = tensor([0.5, -1.0, 2.0, 3.0, -0.7, 1.5])
    gradcheck(lambda x: (x.reshape(3, 2) @ w).sum() + (x.reshape(-1) * weights).sum(), a)


def test_squeeze_and_unsqueeze():
    x = tensor([float(v) for v in range(6)], shape=(1, 2, 1, 3, 1))
    assert x.squeeze().shape == (2, 3) and x.squeeze().data == x.data
    assert x.squeeze(0).shape == (2, 1, 3, 1)
    assert x.squeeze(-1).shape == (1, 2, 1, 3)
    assert x.squeeze((0, 2)).shape == x.squeeze([2, -5]).shape == (2, 3, 1)
    assert x.squeeze((2, 2)).shape == (1, 2, 3, 1)
    # a dim that isn't size 1 stays, as in pytorch
    assert x.squeeze(1).shape == x.shape and x.squeeze((1, 4)).shape == (1, 2, 1, 3)
    assert tensor([[5.0]]).squeeze().shape == () and tensor([[5.0]]).squeeze().data == [5.0]
    assert tensor([1.0, 2.0]).squeeze().shape == (2,)
    assert raises(lambda: x.squeeze(5), IndexError)
    assert raises(lambda: x.squeeze((0, -6)), IndexError)

    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert a.unsqueeze(0).shape == (1, 2, 3) and a.unsqueeze(0).data == a.data
    assert a.unsqueeze(1).shape == (2, 1, 3)
    assert a.unsqueeze(2).shape == a.unsqueeze(-1).shape == (2, 3, 1)
    assert a.unsqueeze(-3).shape == (1, 2, 3)
    assert a.unsqueeze(-2).shape == (2, 1, 3)
    assert tensor([5.0]).reshape(()).unsqueeze(0).shape == (1,)
    assert raises(lambda: a.unsqueeze(3), IndexError)
    assert raises(lambda: a.unsqueeze(-4), IndexError)
    assert a.unsqueeze(1).squeeze(1).shape == a.shape

    # unsqueeze then broadcast: every row of a minus its own mean
    centered = a - a.mean(axis=1).unsqueeze(1)
    assert centered.data == [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]

    weights = tensor([0.5, -1.0, 2.0, 3.0, -0.7, 1.5], shape=(2, 1, 3))
    gradcheck(lambda m: (m.unsqueeze(1) * weights).sum() + (m.unsqueeze(-1).squeeze() * m).sum(), a)
    weights = tensor([0.5 * v - 1.0 for v in range(6)], shape=(2, 3))
    gradcheck(lambda m: (m.squeeze() * weights).sum() + m.squeeze(0).sum(), x)


def test_transpose():
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = a.transpose()
    assert t.shape == (3, 2) and t.data == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    assert a.transpose(0, 1).data == a.transpose(1, 0).data == t.data
    assert t.transpose().data == a.data
    assert a.transpose(0, 0).data == a.data

    # (A B)^T = B^T A^T
    b = tensor([[1.0, -1.0], [0.5, 2.0], [3.0, 0.0]])
    assert (a @ b).transpose().data == (b.transpose() @ a.transpose()).data

    x = tensor([float(v) for v in range(24)], shape=(2, 3, 4))
    y = x.transpose(0, 2)
    assert y.shape == (4, 3, 2)
    assert x.transpose(-1, 0).data == y.data
    for i in range(2):
        for j in range(3):
            for k in range(4):
                assert y.get_element(k, j, i) == x.get_element(i, j, k)
                assert x.transpose().get_element(i, k, j) == x.get_element(i, j, k)

    assert raises(lambda: tensor([1.0, 2.0]).transpose(), IndexError)
    assert raises(lambda: x.transpose(0, 3), IndexError)

    # distinct weights, so a gradient landing in the wrong position would show up
    w = tensor([[1.0], [-2.0]])
    weights = tensor([[0.5, -1.0], [2.0, 3.0], [-0.7, 1.5]])
    gradcheck(lambda m: (m.transpose() @ w).sum() + (m.transpose() * weights).sum(), a)

    weights = tensor([0.5 * v - 3.0 for v in range(24)], shape=(4, 3, 2))
    gradcheck(lambda m: (m.transpose(0, 2) * weights).sum(), x)


def test_permute():
    x = tensor([float(v) for v in range(24)], shape=(2, 3, 4))
    y = x.permute(2, 0, 1)
    assert y.shape == (4, 2, 3)
    for i in range(2):
        for j in range(3):
            for k in range(4):
                assert y.get_element(k, i, j) == x.get_element(i, j, k)
    assert x.permute((2, 0, 1)).data == x.permute(-1, 0, -2).data == y.data
    assert x.permute(0, 1, 2).data == x.data
    assert y.permute(1, 2, 0).data == x.data
    assert x.permute(0, 2, 1).data == x.transpose().data
    assert x.permute(2, 1, 0).data == x.transpose(0, 2).data

    # (B, T, H, d) -> (B, H, T, d), the reorder attention heads need
    z = tensor([float(v) for v in range(120)], shape=(2, 3, 4, 5))
    p = z.permute(0, 2, 1, 3)
    assert p.shape == (2, 4, 3, 5)
    assert all(p.get_element(b, h, t, e) == z.get_element(b, t, h, e)
               for b in range(2) for t in range(3) for h in range(4) for e in range(5))
    assert tensor([1.0, 2.0]).permute(0).data == [1.0, 2.0]

    assert raises(lambda: x.permute(0, 1), ValueError)
    assert raises(lambda: x.permute(0, 1, 2, 3), ValueError)
    assert raises(lambda: x.permute(0, 1, 3), IndexError)
    assert raises(lambda: x.permute(0, 1, -4), IndexError)
    assert raises(lambda: x.permute(0, 1, 1), ValueError)
    assert raises(lambda: x.permute(0, 2, -1), ValueError)

    # distinct weights, so a gradient landing in the wrong position would show up
    weights = tensor([0.5 * v - 3.0 for v in range(24)], shape=(4, 2, 3))
    gradcheck(lambda m: (m.permute(2, 0, 1) * weights).sum(), x)
    weights = tensor([0.1 * v - 6.0 for v in range(120)], shape=(5, 2, 4, 3))
    gradcheck(lambda m: (m.permute(3, 0, 2, 1) * weights).sum() + m.permute(1, 0, 3, 2).sum(), z)


def test_sum_over_axis():
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert a.sum().data == [21.0] and a.sum().shape == ()
    assert a.sum(keepdim=True).shape == (1, 1)
    assert a.sum(axis=0).data == [5.0, 7.0, 9.0] and a.sum(axis=0).shape == (3,)
    assert a.sum(axis=1).data == [6.0, 15.0] and a.sum(axis=1).shape == (2,)
    assert a.sum(axis=-1).data == a.sum(axis=1).data
    assert a.sum(axis=0, keepdim=True).shape == (1, 3)
    assert a.sum(axis=1, keepdim=True).shape == (2, 1)

    x = tensor([float(v) for v in range(24)], shape=(2, 3, 4))
    for axis, shape in [(0, (3, 4)), (1, (2, 4)), (2, (2, 3))]:
        s = x.sum(axis=axis)
        assert s.shape == shape
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    out_index = [i, j, k]
                    del out_index[axis]
                    expected = sum(x.get_element(*(out_index[:axis] + [t] + out_index[axis:]))
                                   for t in range(x.shape[axis]))
                    assert s.get_element(*out_index) == expected

    assert raises(lambda: a.sum(axis=2), IndexError)
    assert raises(lambda: tensor(3.0).sum(axis=0), IndexError)

    # distinct weights, so a gradient landing in the wrong position would show up
    for axis in [0, 1, 2]:
        shape = x.sum(axis=axis).shape
        size = len(x.sum(axis=axis).data)
        weights = tensor([0.7 * v - 2.0 for v in range(size)], shape=shape)
        gradcheck(lambda m: (m.sum(axis=axis) * weights).sum(), x)
    w = tensor([[1.0], [-2.0], [0.5]])
    gradcheck(lambda m: (m.sum(axis=0, keepdim=True) @ w).sum(), a)


def test_cumsum():
    a = tensor([1.0, 2.0, 3.0, 4.0])
    c = a.cumsum(0)
    assert c.data == [1.0, 3.0, 6.0, 10.0] and c.shape == (4,)
    # a[j] is in every running total from position j on, so it's counted 4 - j times
    c.sum().backward()
    assert a.grad == [4.0, 3.0, 2.0, 1.0]

    m = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert m.cumsum(0).data == [1.0, 2.0, 3.0, 5.0, 7.0, 9.0] and m.cumsum(0).shape == (2, 3)
    assert m.cumsum(1).data == [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]
    assert m.cumsum(-1).data == m.cumsum(1).data

    random.seed(41)
    x = rand_shape(2, 3, 4)
    for axis in [0, 1, 2]:
        c = x.cumsum(axis)
        assert c.shape == x.shape
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    index = [i, j, k]
                    expected = math.fsum(x.get_element(*(index[:axis] + [t] + index[axis + 1:]))
                                         for t in range(index[axis] + 1))
                    assert close(c.get_element(*index), expected)
        # the last running total along the axis is the sum over it
        last = [slice(None)] * 3
        last[axis] = -1
        assert c[tuple(last)].data == x.sum(axis=axis).data

        # distinct weights, so a grad landing in the wrong position would show up
        weights = tensor([0.3 * v - 1.5 for v in range(24)], shape=x.shape)
        gradcheck(lambda t: (t.cumsum(axis) * weights).sum(), x)
    gradcheck(lambda t: (t.cumsum(1) * t).sum(), x)
    gradcheck(lambda t: t.cumsum(0).cumsum(2).tanh().sum(), x)

    assert raises(lambda: x.cumsum(3), IndexError)
    assert raises(lambda: x.cumsum(-4), IndexError)
    assert raises(lambda: tensor(3.0).cumsum(0), IndexError)


def test_prod():
    x = tensor([[1.0, 2.0, 3.0], [0.5, -4.0, 1.5]])
    assert x.prod().data == [math.prod(x.data)] and x.prod().shape == ()
    assert x.prod(keepdim=True).shape == (1, 1)
    assert x.prod(axis=1).data == [6.0, -3.0] and x.prod(axis=1).shape == (2,)
    assert x.prod(axis=0).data == [0.5, -8.0, 4.5]
    assert x.prod(axis=-1, keepdim=True).shape == (2, 1)
    for axis in [0, 1, -1]:
        for keepdim in [False, True]:
            assert x.prod(axis, keepdim).shape == x.sum(axis, keepdim).shape
    assert tensor(3.0).prod().data == [3.0]

    random.seed(78)
    x = rand_shape(2, 3, 4, low=0.5, high=1.5)
    for axis in [None, 0, 1, 2]:
        out = x.prod(axis)
        if axis == 1:
            expected = [math.prod(x.get_element(a, k, c) for k in range(3)) for a in range(2) for c in range(4)]
            assert all(close(u, v) for u, v in zip(out.data, expected))
        r = rand_shape(*out.shape)
        gradcheck(lambda t: (t.prod(axis) * r).sum(), x)
    # x used twice: the grads from both add up
    gradcheck(lambda t: t.prod(axis=0).sum() + t.prod(axis=2).sum(), x)
    # signs too
    x = rand_shape(3, 4)
    gradcheck(lambda t: t.prod(axis=1).sum(), x)

    # each grad is the product of the others, also where a value is 0, which dividing the
    # product by it would get wrong. one zero: only its own position gets a grad
    x = tensor([[2.0, 0.0, 3.0, -1.0], [0.0, 5.0, 0.0, 2.0], [1.5, 2.0, 4.0, 0.5]])
    out = x.prod(axis=1)
    assert out.data == [0.0, 0.0, 6.0]
    out.backward()
    assert x.grad == [0.0, -6.0, 0.0, 0.0,
                      0.0, 0.0, 0.0, 0.0,
                      4.0, 3.0, 1.5, 12.0]
    x = tensor([0.0, 7.0])
    gradcheck(lambda t: t.prod(), x)

    assert raises(lambda: x.prod(1), IndexError)
    assert raises(lambda: x.prod(-2), IndexError)


def test_cumprod():
    a = tensor([1.0, 2.0, 3.0, 4.0])
    c = a.cumprod(0)
    assert c.data == [1.0, 2.0, 6.0, 24.0] and c.shape == (4,)
    # 1 + 2 + 6 + 24 with one factor taken out of each term that has it
    c.sum().backward()
    assert a.grad == [33.0, 16.0, 10.0, 6.0]

    m = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert m.cumprod(0).data == [1.0, 2.0, 3.0, 4.0, 10.0, 18.0] and m.cumprod(0).shape == (2, 3)
    assert m.cumprod(1).data == [1.0, 2.0, 6.0, 4.0, 20.0, 120.0]
    assert m.cumprod(-1).data == m.cumprod(1).data

    random.seed(88)
    x = rand_shape(2, 3, 4)
    for axis in [0, 1, 2]:
        c = x.cumprod(axis)
        assert c.shape == x.shape
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    index = [i, j, k]
                    expected = math.prod(x.get_element(*(index[:axis] + [t] + index[axis + 1:]))
                                         for t in range(index[axis] + 1))
                    assert close(c.get_element(*index), expected)
        # the last running product along the axis is the prod over it
        last = [slice(None)] * 3
        last[axis] = -1
        assert c[tuple(last)].data == x.prod(axis=axis).data

        # distinct weights, so a grad landing in the wrong position would show up
        weights = tensor([0.3 * v - 1.5 for v in range(24)], shape=x.shape)
        gradcheck(lambda t: (t.cumprod(axis) * weights).sum(), x)
    # x used twice: the grads from both add up
    gradcheck(lambda t: (t.cumprod(1) * t).sum(), x)
    # in the middle of a graph, the grad has to get past it to x
    gradcheck(lambda t: t.cumprod(0).cumprod(2).tanh().sum(), x)

    # after a zero every running product is 0, but the zero itself still gets a grad:
    # for [2, 0, 3, 4] it is 2 + 2 * 3 + 2 * 3 * 4. a second zero cuts that sum short
    z = tensor([[2.0, 0.0, 3.0, 4.0], [2.0, 0.0, 3.0, 0.0]])
    c = z.cumprod(1)
    assert c.data == [2.0, 0.0, 0.0, 0.0] * 2
    c.sum().backward()
    assert z.grad == [1.0, 32.0, 0.0, 0.0, 1.0, 8.0, 0.0, 0.0]
    gradcheck(lambda t: t.cumprod(1).sum(), z)

    assert raises(lambda: x.cumprod(3), IndexError)
    assert raises(lambda: x.cumprod(-4), IndexError)
    assert raises(lambda: tensor(3.0).cumprod(0), IndexError)


def test_logsumexp():
    def ref(values):
        return math.log(math.fsum(math.exp(v) for v in values))

    x = tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]])
    assert close(x.logsumexp().data[0], ref(x.data)) and x.logsumexp().shape == ()
    assert x.logsumexp(keepdim=True).shape == (1, 1)
    for axis in [0, 1, -1]:
        for keepdim in [False, True]:
            out = x.logsumexp(axis, keepdim)
            assert out.shape == x.sum(axis, keepdim).shape
    assert all(close(a, ref(row)) for a, row in zip(x.logsumexp(axis=1).data, [[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]]))
    assert all(close(a, ref(col)) for a, col in zip(x.logsumexp(axis=0).data, [[1.0, 0.5], [2.0, -1.0], [3.0, 0.0]]))
    assert tensor(3.0).logsumexp().data == [3.0]

    random.seed(26)
    x = rand_shape(2, 3, 4, low=-3, high=3)
    for axis in [None, 0, 1, 2]:
        out = x.logsumexp(axis)
        if axis == 1:
            expected = [ref([x.get_element(a, k, c) for k in range(3)]) for a in range(2) for c in range(4)]
            assert all(close(u, v) for u, v in zip(out.data, expected))
        r = rand_shape(*out.shape)
        gradcheck(lambda t: (t.logsumexp(axis) * r).sum(), x)
    # x used twice: the grads from both add up
    gradcheck(lambda t: t.logsumexp(axis=0).sum() + t.logsumexp(axis=2).sum(), x)

    # numbers whose exp is too big or too small for a float: math.exp(1000) would overflow
    x = tensor([[1000.0, 1000.0], [-1000.0, -1000.0], [1000.0, -1000.0], [-1000.0, 1000.0]])
    assert all(close(a, b) for a, b in zip(x.logsumexp(axis=1).data,
                                           [1000 + math.log(2), -1000 + math.log(2), 1000.0, 1000.0]))

    # a smooth max: between the max and the max + log(n)
    x = rand_shape(5, 6, low=-4, high=4)
    for top, soft in zip(x.max(axis=1).data, x.logsumexp(axis=1).data):
        assert top < soft < top + math.log(6)

    # its grad is the softmax, and log_softmax is x minus it
    x = rand_shape(3, 5)
    x.logsumexp(axis=1).sum().backward()
    assert all(close(a, b) for a, b in zip(x.grad, x.softmax().data))
    diff = x - x.logsumexp(axis=-1, keepdim=True)
    assert all(close(a, b) for a, b in zip(diff.data, x.log_softmax().data))

    # a row of -inf (everything masked) gives -inf, and a row with inf gives inf, and neither
    # gets a grad. one -inf in a row is just left out
    inf = float("inf")
    x = tensor([[-inf, -inf], [0.0, -inf], [inf, 1.0]])
    out = x.logsumexp(axis=1)
    assert out.data == [-inf, 0.0, inf]
    out.backward()
    assert x.grad == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    assert raises(lambda: tensor([[1.0, 2.0]]).logsumexp(axis=2), IndexError)


def test_full_broadcasting():
    col = tensor([[1.0], [2.0], [3.0]])
    row = tensor([10.0, 20.0, 30.0, 40.0])
    out = col + row
    assert out.shape == (3, 4)
    for i in range(3):
        for j in range(4):
            assert out.get_element(i, j) == col.get_element(i, 0) + row.get_element(j)
    assert (row * col).data == (col * row).data

    x = tensor([float(v) for v in range(24)], shape=(2, 3, 4))
    m = tensor([[2.0], [-1.0], [0.5]])
    out = x * m
    assert out.shape == (2, 3, 4)
    for i in range(2):
        for j in range(3):
            for k in range(4):
                assert out.get_element(i, j, k) == x.get_element(i, j, k) * m.get_element(j, 0)

    e = tensor([[1.0, 2.0]]).expand((2, 3, 2))
    assert e.shape == (2, 3, 2) and e.data == [1.0, 2.0] * 6
    assert tensor(5.0).expand((2, 2)).data == [5.0] * 4

    assert raises(lambda: tensor([1.0, 2.0]) + tensor([1.0, 2.0, 3.0]), ValueError)
    assert raises(lambda: tensor([[1.0, 2.0]]).expand((2,)), ValueError)
    assert raises(lambda: tensor([[1.0, 2.0], [3.0, 4.0]]).expand((3, 2)), ValueError)

    # distinct weights, so a grad added to the wrong value would show up
    weights = tensor([0.3 * v - 1.0 for v in range(24)], shape=(2, 3, 4))
    gradcheck(lambda a, b: ((a + b) * weights).sum(), col, row)
    gradcheck(lambda a, b: (a * b * weights).sum(), x, m)
    gradcheck(lambda a: (a.expand((2, 3, 4)) * weights).sum(), tensor([[0.5], [-1.0], [2.0]]))


def test_repeat():
    row = tensor([1.0, 2.0])
    assert row.repeat(3).data == [1.0, 2.0] * 3 and row.repeat(3).shape == (6,)
    assert row.repeat(1).data == row.data
    # extra sizes add dims on the left
    assert row.repeat(2, 1).shape == (2, 2) and row.repeat(2, 1).data == [1.0, 2.0, 1.0, 2.0]
    assert row.repeat(2, 3).shape == (2, 6) and row.repeat((2, 3)).data == [1.0, 2.0] * 6
    assert row.repeat(1, 1, 2).shape == (1, 1, 4)

    m = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert m.repeat(2, 1).data == concat([m, m]).data
    assert m.repeat(1, 2).data == concat([m, m], axis=1).data
    assert m.repeat(1, 1).data == m.data
    # a size-1 dim repeated is what expand does
    col = tensor([[1.0], [2.0]])
    assert col.repeat(1, 3).data == col.expand((2, 3)).data
    assert tensor(5.0).repeat(4).data == [5.0] * 4 and tensor(5.0).repeat(2, 2).shape == (2, 2)
    # 0 copies is an empty tensor
    assert m.repeat(0, 1).shape == (0, 3) and m.repeat(0, 1).data == []

    # 3-d with a new dim, against taking every index mod the input's size by hand
    x = tensor([float(v) for v in range(12)], shape=(2, 3, 2))
    out = x.repeat(2, 3, 1, 2)
    assert out.shape == (2, 6, 3, 4)
    for a in range(2):
        for i in range(6):
            for j in range(3):
                for k in range(4):
                    assert out.get_element(a, i, j, k) == x.get_element(i % 2, j % 3, k % 2), (a, i, j, k)

    for bad in ((2,), (2, -1), (0, -1)):
        assert raises_with(lambda: m.repeat(*bad), ValueError, "repeat needs"), bad

    # backward adds the grads of all the copies
    a = tensor([1.0, 2.0, 3.0])
    (a.repeat(2) * tensor([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])).sum().backward()
    assert a.grad == [11.0, 22.0, 33.0]
    # distinct weights, so a grad added to the wrong value would show up
    weights = tensor([0.1 * v - 7.0 for v in range(144)], shape=(2, 6, 3, 4))
    gradcheck(lambda t: (t.repeat(2, 3, 1, 2) * weights).sum(), x)


def test_mean_and_var_over_axis():
    a = tensor([[1.0, 2.0, 6.0], [4.0, 4.0, 4.0]])
    assert close(a.mean().data[0], 21.0 / 6)
    assert a.mean(axis=0).data == [2.5, 3.0, 5.0] and a.mean(axis=0).shape == (3,)
    assert a.mean(axis=1).data == [3.0, 4.0] and a.mean(axis=-1, keepdim=True).shape == (2, 1)

    v = a.var(axis=1)
    assert v.shape == (2,)
    assert close(v.data[0], ((1 - 3) ** 2 + (2 - 3) ** 2 + (6 - 3) ** 2) / 3) and v.data[1] == 0.0
    assert a.var(axis=0, keepdim=True).shape == (1, 3)
    assert close(a.var(axis=0).data[2], 1.0)
    values = a.data
    m = sum(values) / 6
    assert close(a.var().data[0], sum((x - m) ** 2 for x in values) / 6)

    x = tensor([0.1 * v * v - v for v in range(24)], shape=(2, 3, 4))
    for axis in [0, 1, 2]:
        out = x.mean(axis=axis)
        weights = tensor([0.5 * v - 2.0 for v in range(len(out.data))], shape=out.shape)
        gradcheck(lambda t: (t.mean(axis=axis) * weights).sum() + (t.var(axis=axis) * weights).sum(), x)

    assert raises(lambda: a.mean(axis=2), IndexError)


def test_max_and_argmax():
    a = tensor([[1.0, 7.0, 3.0], [9.0, -2.0, 9.0]])
    assert a.max().data == [9.0] and a.max().shape == ()
    assert a.argmax().data == [3]
    assert a.max(axis=1).data == [7.0, 9.0] and a.argmax(axis=1).data == [1, 0]
    assert a.max(axis=0).data == [9.0, 7.0, 9.0] and a.argmax(axis=0).data == [1, 0, 1]
    assert a.max(axis=-1, keepdim=True).shape == (2, 1)
    assert a.argmax(axis=0, keepdim=True).shape == (1, 3)

    random.seed(5)
    x = tensor([random.uniform(-1, 1) for _ in range(24)], shape=(2, 3, 4))
    for axis in [0, 1, 2]:
        m, idx = x.max(axis=axis), x.argmax(axis=axis)
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    out_index = [i, j, k]
                    del out_index[axis]
                    column = [x.get_element(*(out_index[:axis] + [t] + out_index[axis:]))
                              for t in range(x.shape[axis])]
                    assert m.get_element(*out_index) == max(column)
                    assert idx.get_element(*out_index) == column.index(max(column))

    # ties: the grad goes only to the first max, the one argmax points at
    t = tensor([2.0, 5.0, 5.0])
    t.max().backward()
    assert t.grad == [0.0, 1.0, 0.0]

    assert raises(lambda: a.max(axis=2), IndexError)
    assert raises(lambda: tensor([], shape=(0,)).max(), ValueError)

    for axis in [None, 0, 1, 2]:
        out = x.max(axis=axis)
        weights = tensor([0.5 * v - 2.0 for v in range(len(out.data))], shape=out.shape)
        gradcheck(lambda t: (t.max(axis=axis) * weights).sum(), x)


def test_min_and_argmin():
    a = tensor([[1.0, 7.0, 3.0], [-2.0, 9.0, -2.0]])
    assert a.min().data == [-2.0] and a.min().shape == ()
    assert a.argmin().data == [3]
    assert a.min(axis=1).data == [1.0, -2.0] and a.argmin(axis=1).data == [0, 0]
    assert a.min(axis=0).data == [-2.0, 7.0, -2.0] and a.argmin(axis=0).data == [1, 0, 1]
    assert a.min(axis=-1, keepdim=True).shape == (2, 1)
    assert a.argmin(axis=0, keepdim=True).shape == (1, 3)

    random.seed(38)
    x = tensor([random.uniform(-1, 1) for _ in range(24)], shape=(2, 3, 4))
    for axis in [0, 1, 2]:
        m, idx = x.min(axis=axis), x.argmin(axis=axis)
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    out_index = [i, j, k]
                    del out_index[axis]
                    column = [x.get_element(*(out_index[:axis] + [t] + out_index[axis:]))
                              for t in range(x.shape[axis])]
                    assert m.get_element(*out_index) == min(column)
                    assert idx.get_element(*out_index) == column.index(min(column))

    # ties: the grad goes only to the first min, the one argmin points at
    t = tensor([5.0, 2.0, 2.0])
    t.min().backward()
    assert t.grad == [0.0, 1.0, 0.0]

    assert raises(lambda: a.min(axis=2), IndexError)
    assert raises(lambda: tensor([], shape=(0,)).min(), ValueError)

    for axis in [None, 0, 1, 2]:
        out = x.min(axis=axis)
        weights = tensor([0.5 * v - 2.0 for v in range(len(out.data))], shape=out.shape)
        gradcheck(lambda t: (t.min(axis=axis) * weights).sum(), x)


def test_clamp():
    points = [-3.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 7.0]
    x = tensor(points)
    for lo, hi in [(-0.5, 1.0), (0.0, None), (None, 0.5), (2.0, 2.0)]:
        out = x.clamp(min=lo, max=hi)
        expected = [min(max(v, lo if lo is not None else -math.inf), hi if hi is not None else math.inf) for v in points]
        assert out.data == expected, (lo, hi)

        # slope 1 where the value is inside the range, bounds included, and 0 where it was cut off
        weights = [0.5 * k - 1.0 for k in range(len(points))]
        x.grad = [0.0] * len(points)
        (out * tensor(weights)).sum().backward()
        for v, w, g in zip(points, weights, x.grad):
            inside = (lo is None or v >= lo) and (hi is None or v <= hi)
            assert g == (w if inside else 0.0), (lo, hi, v)

    # clamp(min=0) is relu, and it can stand in for relu6, min(max(x, 0), 6)
    assert x.clamp(min=0.0).data == x.relu().data
    assert x.clamp(0.0, 6.0).data == [0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 1.0, 2.0, 6.0]
    assert x.clamp(max=1).data == [-3.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1, 1]

    # finite differences need room on both sides, so keep the points away from the bounds
    random.seed(39)
    a = tensor([[random.uniform(-2, 2) for _ in range(5)] for _ in range(3)])
    lo, hi = -0.7, 0.9
    assert all(abs(v - lo) > 1e-3 and abs(v - hi) > 1e-3 for v in a.data)
    gradcheck(lambda t: (t.clamp(lo, hi) * t).sum(), a)

    assert raises(lambda: x.clamp(), ValueError)
    assert raises(lambda: x.clamp(1.0, 0.0), ValueError)


def test_maximum_minimum():
    a = tensor([[1.0, 5.0, -2.0], [0.0, -3.0, 4.0]])
    b = tensor([[2.0, 3.0, -2.0], [-1.0, -1.0, 4.0]])
    weights = tensor([[1.0, 10.0, 100.0], [2.0, 20.0, 200.0]])
    out = a.maximum(b)
    assert out.data == [2.0, 5.0, -2.0, 0.0, -1.0, 4.0] and out.shape == (2, 3)
    # the bigger side gets the grad, and a tie gives each side half
    (out * weights).sum().backward()
    assert a.grad == [0.0, 10.0, 50.0, 2.0, 0.0, 100.0]
    assert b.grad == [1.0, 0.0, 50.0, 0.0, 20.0, 100.0]

    a, b = tensor(a.data, shape=(2, 3)), tensor(b.data, shape=(2, 3))
    out = a.minimum(b)
    assert out.data == [1.0, 3.0, -2.0, -1.0, -3.0, 4.0] and out.shape == (2, 3)
    (out * weights).sum().backward()
    assert a.grad == [1.0, 0.0, 50.0, 0.0, 20.0, 100.0]
    assert b.grad == [0.0, 10.0, 50.0, 2.0, 0.0, 100.0]

    # with itself every position is a tie, and the two halves add up to 1
    c = tensor([1.0, -2.0])
    assert c.maximum(c).data == c.minimum(c).data == c.data
    c.maximum(c).sum().backward()
    assert c.grad == [1.0, 1.0]

    # against a number: maximum(0) is relu
    x = tensor([-1.5, 0.5, 3.0])
    assert x.maximum(0).data == x.relu().data and x.minimum(1.0).data == [-1.5, 0.5, 1.0]

    # broadcasting: (2, 1) with (3,), and python's max and min on every pair
    random.seed(89)
    p, q = rand_shape(2, 1), rand_shape(3)
    assert p.maximum(q).shape == p.minimum(q).shape == (2, 3)
    assert p.maximum(q).data == [max(u, v) for u in p.data for v in q.data]
    assert p.minimum(q).data == [min(u, v) for u in p.data for v in q.data]
    gradcheck(lambda s, t: (s.maximum(t) * weights).sum(), p, q)
    gradcheck(lambda s, t: (s.minimum(t) * weights).sum(), p, q)

    # in the middle of a graph, with both inputs used twice
    y, z = rand_shape(2, 3), rand_shape(2, 3)
    gradcheck(lambda s, t: (s.maximum(t) * s * t).sum(), y, z)
    gradcheck(lambda s, t: ((s * t).maximum(s.tanh()) * t).sum(), y, z)
    gradcheck(lambda s, t: ((s * t).minimum(s.tanh()) * t).sum(), y, z)

    assert raises(lambda: a.maximum(tensor([1.0, 2.0])), ValueError)
    assert raises(lambda: a.minimum(tensor([1.0, 2.0])), ValueError)


def test_norm():
    x = tensor([[3.0, 4.0], [-5.0, 12.0]])
    out = x.norm(axis=1)
    assert out.data == [5.0, 13.0] and out.shape == (2,)
    # each row scaled to length 1, times the weight on its output
    (out * tensor([1.0, 2.0])).sum().backward()
    assert all(close(g, e) for g, e in zip(x.grad, [3 / 5, 4 / 5, -10 / 13, 24 / 13]))
    assert close(x.norm().data[0], math.sqrt(9 + 16 + 25 + 144)) and x.norm().shape == ()
    assert x.norm(keepdim=True).shape == (1, 1)
    assert tensor(-3.0).norm().data == [3.0]

    random.seed(90)
    x = rand_shape(2, 3, 4)
    for axis in [None, 0, 1, 2, -1]:
        for keepdim in [False, True]:
            assert x.norm(axis, keepdim).shape == x.sum(axis, keepdim).shape
        out = x.norm(axis)
        assert all(close(v, math.sqrt(s)) for v, s in zip(out.data, (x * x).sum(axis).data))
        r = rand_shape(*out.shape)
        gradcheck(lambda t: (t.norm(axis) * r).sum(), x)
    # x used twice, in the middle of a graph: rows scaled to length 1
    r = rand_shape(2, 3, 4)
    gradcheck(lambda t: (t.tanh() / t.tanh().norm(axis=2, keepdim=True) * r).sum() + (t.norm(0) * t).sum(), x)

    # zeros get a grad of 0, not nan, and don't disturb the other rows
    z = tensor([[0.0, 0.0], [3.0, 4.0]])
    out = z.norm(axis=1)
    assert out.data == [0.0, 5.0]
    out.sum().backward()
    assert z.grad[:2] == [0.0, 0.0] and all(close(g, e) for g, e in zip(z.grad[2:], [0.6, 0.8]))

    assert raises(lambda: x.norm(3), IndexError)
    assert raises(lambda: x.norm(-4), IndexError)


def test_elu():
    values = [-30.0, -2.0, -0.5, 0.0, 0.5, 3.0]
    for alpha in [1.0, 0.3]:
        x = tensor(values)
        out = x.elu(alpha)
        assert all(close(v, a if a > 0 else alpha * math.expm1(a)) for v, a in zip(out.data, values))
        weights = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0]
        (out * tensor(weights)).sum().backward()
        assert all(close(g, w * (1.0 if a > 0 else alpha * math.exp(a))) for g, w, a in zip(x.grad, weights, values))
    assert tensor(values).elu().data == tensor(values).elu(1.0).data

    random.seed(91)
    x = rand_shape(2, 3)
    assert x.elu().shape == (2, 3)
    # in the middle of a graph, with x used twice
    gradcheck(lambda t: ((t * 2.0).elu(0.7) * t).sum(), x)
    gradcheck(lambda t: (t.elu() * t).sum(), x)


def test_where():
    cond = [[True, False, True], [False, False, True]]
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = tensor([[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]])
    out = where(cond, a, b)
    assert out.shape == (2, 3) and out.data == [1.0, -2.0, 3.0, -4.0, -5.0, 6.0]
    # a condition tensor counts nonzero as true
    assert where(tensor([[1, 0, 2], [0, 0, -1]]), a, b).data == out.data

    # each grad goes to the side that was picked
    weights = tensor([[0.5, -1.0, 2.0], [3.0, -0.25, 1.5]])
    (out * weights).sum().backward()
    assert a.grad == [0.5, 0.0, 2.0, 0.0, 0.0, 1.5]
    assert b.grad == [0.0, -1.0, 0.0, 3.0, -0.25, 0.0]

    # broadcasting: a (2, 3) condition, a (3,) row and a number
    row = tensor([10.0, 20.0, 30.0])
    out = where(cond, row, 0.5)
    assert out.data == [10.0, 0.5, 30.0, 0.5, 0.5, 30.0]
    (out * weights).sum().backward()
    assert row.grad == [0.5, 0.0, 2.0 + 1.5]
    # a (2, 1) condition picks whole rows, and b alone can set the shape too
    assert where([[True], [False]], a, b).data == [1.0, 2.0, 3.0, -4.0, -5.0, -6.0]
    assert where([True, False, True], 0.0, b).data == [0.0, -2.0, 0.0, 0.0, -5.0, 0.0]

    random.seed(39)
    x, y = rand_tensor(2, 3), rand_tensor(1, 3)
    gradcheck(lambda p, q: (where(cond, p * q, p.tanh()) * weights).sum(), x, y)
    # p is used twice, so its grads from where and from * have to add up
    z = rand_tensor(2, 3)
    gradcheck(lambda p, q: (where(cond, p, q) * p).sum(), x, z)

    # the condition only chooses: it gets no grad and isn't in the graph
    c = tensor([1.0, 0.0])
    picked = where(c, tensor([1.0, 2.0]), tensor([3.0, 4.0]))
    assert c not in picked._prev
    picked.sum().backward()
    assert c.grad == [0.0, 0.0]

    # masking: -inf scores get probability 0, and no grad and no nan flow to them
    scores = tensor([[0.3, 1.2, -0.7, 2.0]])
    mask = [[True, True, False, True]]
    probs = where(mask, scores, float("-inf")).softmax()
    kept = [math.exp(v) for v in [0.3, 1.2, 2.0]]
    assert all(close(p, e) for p, e in zip([probs.data[0], probs.data[1], probs.data[3]], [k / sum(kept) for k in kept]))
    assert probs.data[2] == 0.0
    (probs * tensor([[1.0, -2.0, 5.0, 0.5]])).sum().backward()
    assert scores.grad[2] == 0.0 and all(g == g for g in scores.grad)

    assert raises(lambda: where([True, False], a, b), ValueError)
    assert raises(lambda: where(cond, a, tensor([1.0, 2.0])), ValueError)


def test_cosine_similarity():
    def ref(u, v):
        dot = sum(x * y for x, y in zip(u, v))
        return dot / max(math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v)), 1e-8)

    # same direction, right angles, opposite, and one in between
    a = tensor([[1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [1.0, -1.0, 2.0], [3.0, 4.0, 0.0]])
    b = tensor([[2.0, 4.0, 6.0], [0.0, 5.0, 0.0], [-2.0, 2.0, -4.0], [4.0, 3.0, 0.0]])
    out = cosine_similarity(a, b)
    assert out.shape == (4,)
    assert all(close(x, e) for x, e in zip(out.data, [1.0, 0.0, -1.0, 24 / 25]))

    # along axis 0, and a (3,) row broadcast against every row of a (4, 3) batch
    random.seed(68)
    x, y = rand_tensor(4, 3), rand_tensor(4, 3)
    cols = cosine_similarity(x, y, axis=0)
    assert cols.shape == (3,)
    for j in range(3):
        assert close(cols.data[j], ref(x.data[j::3], y.data[j::3]))
    row = tensor([0.5, -1.0, 2.0])
    out = cosine_similarity(x, row)
    assert out.shape == (4,)
    for i in range(4):
        assert close(out.data[i], ref(x.data[3 * i:3 * i + 3], row.data))

    # grads, also through the broadcast row and along axis 0
    w = tensor([0.3, -1.2, 2.0, 0.7])
    gradcheck(lambda p, q: (cosine_similarity(p, q) * w).sum(), x, y)
    gradcheck(lambda p, q: (cosine_similarity(p, q) * w).sum(), x, row)
    gradcheck(lambda p, q: (cosine_similarity(p, q, axis=0) * tensor([1.0, -2.0, 0.5])).sum(), x, y)
    # the result doesn't change when a is scaled, so its grad is at right angles to a
    p = tensor([1.0, 2.0, -0.5])
    cosine_similarity(p, tensor([0.3, 0.1, 0.9])).backward()
    assert abs(sum(g * v for g, v in zip(p.grad, p.data))) < 1e-12

    # zero vectors give 0, and no nan or inf in the grads
    z, v = tensor([[0.0, 0.0], [0.0, 0.0]]), tensor([[0.0, 0.0], [1.0, 2.0]])
    out = cosine_similarity(z, v)
    assert out.data == [0.0, 0.0]
    out.sum().backward()
    assert all(math.isfinite(g) for g in z.grad + v.grad)
    assert z.grad[:2] == [0.0, 0.0] and v.grad == [0.0, 0.0, 0.0, 0.0]
    # tiny vectors: |a| |b| = 1e-10 is under eps, so the result is 1e-10 / 1e-8, not 1
    tiny = tensor([1e-5, 0.0])
    assert close(cosine_similarity(tiny, tiny).data[0], 0.01)

    assert raises_with(lambda: cosine_similarity(a, b, eps=0.0), ValueError, "eps")
    assert raises(lambda: cosine_similarity(a, tensor([1.0, 2.0])), ValueError)


def test_einsum():
    def same(u, v):
        return u.shape == v.shape and all(close(p, q) for p, q in zip(u.data, v.data))

    random.seed(85)
    a, b, c = rand_shape(2, 3), rand_shape(3, 4), rand_shape(4, 2)
    x, y = rand_shape(3), rand_shape(4)
    sq = rand_shape(3, 3)
    p, q = rand_shape(2, 3, 4), rand_shape(2, 4, 5)

    # against the ops macrograd already has
    assert same(einsum("ij,jk->ik", a, b), a @ b)
    assert same(einsum("ij, jk -> ik", a, b), a @ b)
    assert same(einsum("bij,bjk->bik", p, q), p @ q)
    assert same(einsum("ij,jk,kl->il", a, b, c), a @ b @ c)
    assert einsum("ij->ji", a).data == a.transpose().data
    assert einsum("ijk->kij", p).data == p.permute(2, 0, 1).data
    assert same(einsum("ij->i", a), a.sum(axis=1)) and same(einsum("ij->j", a), a.sum(axis=0))
    assert same(einsum("ij->", a), a.sum()) and einsum("ij->", a).shape == ()
    assert same(einsum("i,i->", x, x), (x * x).sum())
    assert same(einsum("i,j->ij", x, y), x.reshape(3, 1) * y.reshape(1, 4))
    assert same(einsum("ij,ij->ij", a, a), a * a)
    assert same(einsum(",i->i", tensor(2.0), x), x * 2.0)
    # i, j, k and the bilinear form x^T sq x
    assert close(einsum("i,ij,j->", x, sq, x).data[0],
                 math.fsum(x.data[i] * sq.get_element(i, j) * x.data[j] for i in range(3) for j in range(3)))

    # a letter twice in one operand walks the diagonal
    assert einsum("ii->i", sq).data == [sq.get_element(i, i) for i in range(3)]
    assert close(einsum("ii->", sq).data[0], math.fsum(sq.get_element(i, i) for i in range(3)))
    assert same(einsum("ii,i->i", sq, x), einsum("ii->i", sq) * x)

    # without ->, the output is the letters used once, in alphabetical order
    assert same(einsum("ij,jk", a, b), a @ b)
    assert einsum("ba", a).data == a.transpose().data
    assert same(einsum("i,i", x, x), (x * x).sum())
    assert same(einsum("ii", sq), einsum("ii->", sq))
    assert einsum("ij", a).data == a.data

    for args in (("ij,jk->ij", a),                   # 2 operands, 1 tensor
                 ("ij->ij", a, b),                   # 1 operand, 2 tensors
                 ("ijk->i", a),                      # 3 letters for 2 dims
                 ("ij,jk->ik", a, a),                # j is 3 in a and 2 in a
                 ("ij->k", a),                       # k isn't an input letter
                 ("ij->ii", sq),                     # an output letter twice
                 ("...j->j", a),                     # no ellipsis
                 ("i1->i", a)):
        assert raises(lambda: einsum(*args), ValueError), args[0]

    # backward: the same tensor twice gets both grads
    v = tensor([1.0, 2.0, 3.0])
    einsum("i,i->", v, v).backward()
    assert v.grad == [2.0, 4.0, 6.0]
    # the trace sends 1 to each diagonal value and nothing elsewhere
    m = tensor([[1.0, 2.0], [3.0, 4.0]])
    einsum("ii->", m).backward()
    assert m.grad == [1.0, 0.0, 0.0, 1.0]

    # distinct weights, so a gradient landing in the wrong position would show up
    w = tensor([0.5 * v - 2.0 for v in range(8)], shape=(2, 4))
    gradcheck(lambda s, t: (einsum("ij,jk->ik", s, t) * w).sum(), a, b)
    w = tensor([0.3 * v - 1.0 for v in range(4)], shape=(2, 2))
    gradcheck(lambda s, t, u: (einsum("ij,jk,kl->il", s, t, u) * w).sum(), a, b, c)
    w = tensor([0.2 * v - 3.0 for v in range(30)], shape=(2, 5, 3))
    gradcheck(lambda s, t: (einsum("bij,bjk->bki", s, t) * w).sum(), p, q)
    gradcheck(lambda s, t: einsum("i,ij,j->", t, s, t), sq, x)
    gradcheck(lambda s: (einsum("ii->i", s) * x).sum() + einsum("ii", s), sq)


def test_getitem():
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert a[1].data == [4.0, 5.0, 6.0] and a[1].shape == (3,)
    assert a[-1].data == a[1].data
    assert a[0, 2].data == [3.0] and a[0, 2].shape == ()
    assert a[:, 1].data == [2.0, 5.0] and a[:, 1].shape == (2,)
    assert a[:, ::2].data == [1.0, 3.0, 4.0, 6.0] and a[:, ::2].shape == (2, 2)
    assert a[0:1].shape == (1, 3)
    assert a[:, ::-1].data == [3.0, 2.0, 1.0, 6.0, 5.0, 4.0]
    assert a[[1, 0, 1]].data == [4.0, 5.0, 6.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert a[5:].shape == (0, 3)

    x = tensor([float(v) for v in range(24)], shape=(2, 3, 4))
    y = x[1, 1:, [3, 0]]
    assert y.shape == (2, 2)
    for j in range(2):
        for k, c in enumerate([3, 0]):
            assert y.get_element(j, k) == x.get_element(1, j + 1, c)

    assert raises(lambda: a[2], IndexError)
    assert raises(lambda: a[0, 0, 0], IndexError)
    assert raises(lambda: a[[0, 3]], IndexError)
    assert raises(lambda: a[0.5], TypeError)

    # a repeated row gets its grad added twice
    rows = a[[1, 1]]
    rows.sum().backward()
    assert a.grad == [0.0, 0.0, 0.0, 2.0, 2.0, 2.0]

    weights = tensor([[0.5, -1.0], [2.0, 3.0], [-0.7, 1.5]])
    gradcheck(lambda t: (t[1, :, [3, 0, 3]] * tensor([0.5, -1.0, 2.0])).sum()
              + (t[:, 1:, 0].transpose() * weights[:2]).sum(), x)


def test_one_hot():
    out = one_hot([2, 0, 1], 4)
    assert out.shape == (3, 4)
    assert out.data == [0.0, 0.0, 1.0, 0.0,
                        1.0, 0.0, 0.0, 0.0,
                        0.0, 1.0, 0.0, 0.0]
    # num_classes from the largest id, nested lists, tensors and whole-number floats
    assert one_hot([1, 3]).shape == (2, 4)
    grid = one_hot([[0, 2], [1, 1]], 3)
    assert grid.shape == (2, 2, 3) and grid.data == [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0]
    assert one_hot(tensor([1.0, 0.0]), 2).data == [0.0, 1.0, 1.0, 0.0]
    assert one_hot(tensor(2.0), 3).shape == (3,)
    # every row sums to 1 and argmax gives the ids back
    random.seed(7)
    ids = [random.randrange(5) for _ in range(20)]
    h = one_hot(ids, 5)
    assert h.sum(axis=1).data == [1.0] * 20
    assert h.argmax(axis=1).data == ids

    # one_hot(ids) @ table picks the rows, like an embedding, and only the picked rows
    # of the table get grads, once per time they were picked
    emb = embedding(5, 3)
    picked = one_hot(ids, 5) @ emb.weight
    assert all(close(a, b) for a, b in zip(picked.data, emb(ids).data))
    picked.sum().backward()
    assert emb.weight.grad == [float(ids.count(r)) for r in range(5) for _ in range(3)]
    # a constant: no children, nothing to send grads to
    assert not h._prev

    # one-hot targets in cross_entropy_loss give the same loss as nll on the ids
    logits = tensor([[random.uniform(-2, 2) for _ in range(5)] for _ in range(20)])
    assert close(logits.cross_entropy_loss(one_hot(ids, 5)).data[0], logits.log_softmax().nll_loss(ids).data[0])

    for bad in ([-1], [1.5], [True], [3]):
        assert raises(lambda: one_hot(bad, 3), ValueError), bad
    for n in (0, 2.0, True, -1):
        assert raises(lambda: one_hot([0], n), ValueError), n
    assert raises(lambda: one_hot([]), ValueError)
    assert one_hot([], 3).shape == (0, 3)


def test_roll():
    row = tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    assert row.roll(1).data == [5.0, 1.0, 2.0, 3.0, 4.0]
    assert row.roll(-2).data == [3.0, 4.0, 5.0, 1.0, 2.0]
    # whole turns change nothing, and bigger shifts wrap
    assert row.roll(0).data == row.data and row.roll(5).data == row.data and row.roll(-10).data == row.data
    assert row.roll(7).data == row.roll(2).data
    assert row.roll(3).roll(-3).data == row.data

    # 3-d along each axis, against moving every index by hand
    cube = tensor([[[float(100 * i + 10 * j + k) for k in range(4)] for j in range(3)] for i in range(2)])
    for axis, shift in ((0, 1), (1, 2), (2, -1), (-1, 3), (-3, 5)):
        out = cube.roll(shift, axis=axis)
        assert out.shape == cube.shape
        a = axis % 3
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    idx = [i, j, k]
                    idx[a] = (idx[a] - shift) % cube.shape[a]
                    assert out.get_element(i, j, k) == cube.get_element(*idx), (axis, shift, i, j, k)
    # axis=None rolls the flat values and keeps the shape
    flat = cube.roll(5)
    assert flat.shape == cube.shape and flat.data == cube.data[-5:] + cube.data[:-5]

    # backward rolls the grad back
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    weights = tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    (a.roll(1, axis=1) * weights).sum().backward()
    assert a.grad == [20.0, 30.0, 10.0, 50.0, 60.0, 40.0]
    b = tensor([[0.3, -1.2, 0.8], [2.0, 0.7, -0.4]])
    gradcheck(lambda b: (b.roll(1, axis=0) * b.roll(-1) * b).sum(), b)

    for bad in (1.5, True, "1"):
        assert raises(lambda: row.roll(bad), ValueError), bad
    for axis in (1, -2, 0.0, True):
        assert raises(lambda: row.roll(1, axis=axis), ValueError), axis


def test_flip():
    row = tensor([1.0, 2.0, 3.0, 4.0])
    assert row.flip(0).data == [4.0, 3.0, 2.0, 1.0]
    assert row.flip(-1).data == row.flip((0,)).data == row.flip([0]).data
    assert row.flip(0).flip(0).data == row.data
    # no dims leaves the values as they are
    assert row.flip().data == row.data

    m = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert m.flip(0).data == [4.0, 5.0, 6.0, 1.0, 2.0, 3.0]
    assert m.flip(1).data == [3.0, 2.0, 1.0, 6.0, 5.0, 4.0]
    # both dims is half a turn: the flat values come out backwards
    assert m.flip(0, 1).data == m.flip((1, 0)).data == m.data[::-1]

    # 3-d against reversing each index by hand, for every set of dims
    cube = tensor([[[float(100 * i + 10 * j + k) for k in range(4)] for j in range(3)] for i in range(2)])
    for dims in ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2), (-1, 0)):
        out = cube.flip(dims)
        assert out.shape == cube.shape
        flipped = {d % 3 for d in dims}
        for i in range(2):
            for j in range(3):
                for k in range(4):
                    idx = [i, j, k]
                    for d in flipped:
                        idx[d] = cube.shape[d] - 1 - idx[d]
                    assert out.get_element(i, j, k) == cube.get_element(*idx), (dims, i, j, k)

    # a size-1 dim and a scalar have nothing to reverse
    col = tensor([[1.0], [2.0]])
    assert col.flip(1).data == col.data
    assert tensor(5.0).flip().data == [5.0]

    assert raises(lambda: m.flip(2), IndexError)
    assert raises(lambda: m.flip(-3), IndexError)
    assert raises(lambda: m.flip(0, 0), ValueError)
    assert raises(lambda: m.flip(1, -1), ValueError)

    # backward reverses the grad the same way
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    weights = tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    (a.flip(1) * weights).sum().backward()
    assert a.grad == [30.0, 20.0, 10.0, 60.0, 50.0, 40.0]
    # distinct weights, so a gradient landing in the wrong position would show up
    weights = tensor([0.5 * v - 6.0 for v in range(24)], shape=(2, 3, 4))
    gradcheck(lambda c: (c.flip(0, 2) * weights).sum() + (c.flip(1) * c).sum(), cube)


def test_tril_triu():
    x = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    assert x.tril().data == [1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0]
    assert x.triu().data == [1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 0.0, 9.0]
    assert x.tril(1).data == [1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    assert x.triu(-1).data == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0]
    assert x.tril(-3).data == [0.0] * 9 and x.triu(3).data == [0.0] * 9
    # tril(k) and triu(k + 1) split the matrix between them, for wide, tall and batched ones
    random.seed(8)
    for shape in ((3, 5), (5, 2), (2, 3, 4)):
        n = 1
        for d in shape:
            n *= d
        m = tensor([random.uniform(-1, 1) for _ in range(n)]).reshape(*shape)
        for k in (-2, -1, 0, 1, 3):
            low, up = m.tril(k), m.triu(k + 1)
            assert low.shape == shape and all(a + b == c for a, b, c in zip(low.data, up.data, m.data)), (shape, k)
            assert all(a == 0.0 or b == 0.0 for a, b in zip(low.data, up.data))
    # every matrix of a batch the same way
    batch = tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    assert batch.triu().data == [1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0]

    # ones(T, T).tril() is the causal mask: attention built with it is causal attention
    T, d = 4, 3
    q = tensor([[random.uniform(-1, 1) for _ in range(d)] for _ in range(T)])
    k = tensor([[random.uniform(-1, 1) for _ in range(d)] for _ in range(T)])
    v = tensor([[random.uniform(-1, 1) for _ in range(d)] for _ in range(T)])
    allowed = tensor([[1.0] * T for _ in range(T)]).tril()
    by_mask = where(allowed, (q @ k.transpose()) * d ** -0.5, float("-inf")).softmax() @ v
    causal = scaled_dot_product_attention(q, k, v, causal=True)
    assert all(close(a, b) for a, b in zip(by_mask.data, causal.data))

    # the kept values get their grads, the zeroed ones none
    a = tensor([[1.0, 2.0], [3.0, 4.0]])
    (a.tril() * tensor([[10.0, 20.0], [30.0, 40.0]])).sum().backward()
    assert a.grad == [10.0, 0.0, 30.0, 40.0]
    b = tensor([[0.3, -1.2, 0.8], [2.0, 0.7, -0.4]])
    gradcheck(lambda b: (b.triu(1) * b.tril() + b.tril(-1) * b).sum(), b)

    assert raises(lambda: tensor([1.0, 2.0]).tril(), ValueError)
    for bad in (0.5, True, "1"):
        assert raises(lambda: x.triu(bad), ValueError), bad


def test_pad():
    x = tensor([[1.0, 2.0], [3.0, 4.0]])
    y = x.pad([(1, 0), (0, 2)], value=9.0)
    assert y.shape == (3, 4)
    assert y.data == [9.0, 9.0, 9.0, 9.0,
                      1.0, 2.0, 9.0, 9.0,
                      3.0, 4.0, 9.0, 9.0]
    # one pair pads only the last dim; no pairs, or all zeros, leaves the values as they are
    assert x.pad([(2, 1)]).data == [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0]
    assert x.pad([]).data == x.data and x.pad([(0, 0), (0, 0)]).shape == (2, 2)
    # 1-d and 3-d
    assert tensor([5.0]).pad([(1, 2)], value=-1.0).data == [-1.0, 5.0, -1.0, -1.0]
    cube = tensor([[[float(100 * i + 10 * j + k) for k in range(2)] for j in range(3)] for i in range(2)])
    padded = cube.pad([(1, 1), (0, 0), (2, 0)])
    assert padded.shape == (4, 3, 4)
    for i in range(4):
        for j in range(3):
            for k in range(4):
                want = cube.get_element(i - 1, j, k - 2) if 1 <= i <= 2 and k >= 2 else 0.0
                assert padded.get_element(i, j, k) == want, (i, j, k)

    # backward: each value of x gets the grad at its spot, the border's grads go nowhere
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    weights = tensor([[float(10 * r + c) for c in range(5)] for r in range(4)])
    (a.pad([(1, 1), (1, 1)]) * weights).sum().backward()
    assert a.grad == [11.0, 12.0, 13.0, 21.0, 22.0, 23.0]
    gradcheck(lambda a: (a.pad([(2, 0), (1, 3)], value=0.5) * a.pad([(1, 1), (2, 2)])).sum(), tensor([[0.3, -1.2], [2.0, 0.7]]))

    # padding then a convolution without padding is conv2d's own padding, values and grads
    random.seed(5)
    img = tensor([random.uniform(-1, 1) for _ in range(2 * 3 * 5 * 4)]).reshape(2, 3, 5, 4)
    w = tensor([random.uniform(-1, 1) for _ in range(4 * 3 * 3 * 3)]).reshape(4, 3, 3, 3)
    by_pad = img.pad([(1, 1), (1, 1)]).conv2d(w)
    built_in = img.conv2d(w, padding=1)
    assert by_pad.shape == built_in.shape == (2, 4, 5, 4)
    assert all(close(p, q) for p, q in zip(by_pad.data, built_in.data))
    by_pad.sum().backward()
    grads = (list(img.grad), list(w.grad))
    img.grad, w.grad = [0.0] * len(img.data), [0.0] * len(w.data)
    built_in.sum().backward()
    assert all(close(p, q) for p, q in zip(grads[0], img.grad))
    assert all(close(p, q) for p, q in zip(grads[1], w.grad))

    for bad in ([(1, 1)] * 3, [(1,)], [(-1, 0)], [(1.5, 0)], [(True, 0)]):
        assert raises(lambda: x.pad(bad), ValueError), bad


def test_gather():
    # by hand: along axis 1 each row picks its own columns, along axis 0 each column its own row
    a = tensor([[1.0, 5.0, 2.0], [7.0, 0.0, 3.0]])
    g = a.gather(1, [[2, 0], [1, 1]])
    assert g.data == [2.0, 1.0, 0.0, 0.0] and g.shape == (2, 2)
    g = a.gather(0, [[1, 0, 0]])
    assert g.data == [7.0, 5.0, 2.0] and g.shape == (1, 3)
    assert a.gather(-1, [[2, 0], [1, 1]]).data == a.gather(1, [[2, 0], [1, 1]]).data
    # whole-number floats and a tensor index work too
    assert a.gather(1, tensor([[2.0], [0.0]])).data == [2.0, 7.0]
    # picking at the argmax gives the max
    assert a.gather(1, a.argmax(axis=1, keepdim=True)).data == a.max(axis=1, keepdim=True).data

    # 3-d, against picking each value with get_element
    random.seed(63)
    x = rand_shape(2, 3, 4)
    for axis in [0, 1, 2]:
        shape = [2, 3, 4]
        shape[axis] = 5
        n = shape[0] * shape[1] * shape[2]
        index = tensor([random.randrange(x.shape[axis]) for _ in range(n)], shape=shape)
        g = x.gather(axis, index)
        assert g.shape == tuple(shape)
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    spot = [i, j, k]
                    spot[axis] = index.get_element(i, j, k)
                    assert g.get_element(i, j, k) == x.get_element(*spot)
        # 5 picks from 4 or fewer positions, so some are picked more than once and their grads add up
        weights = tensor([0.3 * v - 1.5 for v in range(n)], shape=shape)
        gradcheck(lambda t: (t.gather(axis, index) * weights).sum(), x)
        x.gather(axis, index).sum().backward()
        assert index.grad == [0.0] * n
    gradcheck(lambda t: t.gather(1, [[[0, 2, 2, 1]], [[1, 1, 0, 0]]]).tanh().sum() + (t * t).sum(), x)

    # each row's log probability of its label is what nll_loss averages
    logits = rand_shape(4, 5)
    labels = [3, 0, 4, 3]
    picked = logits.log_softmax().gather(1, [[y] for y in labels])
    assert close(-picked.mean().data[0], logits.log_softmax().nll_loss(labels).data[0])
    gradcheck(lambda t: -t.log_softmax().gather(1, [[y] for y in labels]).mean(), logits)

    assert raises_with(lambda: a.gather(1, [2, 0]), ValueError, "shaped like")
    assert raises_with(lambda: a.gather(1, [[0], [1], [2]]), ValueError, "shaped like")
    assert raises_with(lambda: a.gather(0, [[0, 1]]), ValueError, "shaped like")
    assert raises_with(lambda: a.gather(1, [[3], [0]]), IndexError, "out of range")
    assert raises_with(lambda: a.gather(1, [[-1], [0]]), IndexError, "out of range")
    assert raises_with(lambda: a.gather(1, [[0.5], [0]]), TypeError, "whole-number")
    assert raises_with(lambda: a.gather(1, [[True], [0]]), TypeError, "whole-number")
    assert raises(lambda: a.gather(2, [[0], [0]]), IndexError)


def test_scatter_add():
    # by hand: along axis 1 each row sends its values to its own columns, along axis 0
    # each column to its own rows, and values sent to the same spot both add in
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    s = tensor([[10.0, 20.0], [30.0, 40.0]])
    out = a.scatter_add(1, [[2, 0], [1, 1]], s)
    assert out.shape == (2, 3) and out.data == [21.0, 2.0, 13.0, 4.0, 75.0, 6.0]
    assert a.data == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    out = a.scatter_add(0, [[1, 0, 1]], tensor([[10.0, 20.0, 30.0]]))
    assert out.data == [1.0, 22.0, 3.0, 14.0, 5.0, 36.0]
    assert a.scatter_add(-1, tensor([[2.0], [0.0]]), tensor([[1.0], [1.0]])).data == [1.0, 2.0, 4.0, 5.0, 5.0, 6.0]

    # 3-d, against adding each value in by hand
    random.seed(86)
    x = rand_shape(2, 3, 4)
    for axis in [0, 1, 2]:
        shape = [2, 3, 4]
        shape[axis] = 5
        n = shape[0] * shape[1] * shape[2]
        index = tensor([random.randrange(x.shape[axis]) for _ in range(n)], shape=shape)
        src = rand_shape(*shape)
        out = x.scatter_add(axis, index, src)
        expected = list(x.data)
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    spot = [i, j, k]
                    spot[axis] = index.get_element(i, j, k)
                    expected[sum(p * st for p, st in zip(spot, x.strides))] += src.get_element(i, j, k)
        assert out.shape == x.shape and all(close(p, q) for p, q in zip(out.data, expected))
        # gather is its transpose: <scatter_add(0, index, src), y> = <src, y.gather(index)>
        y = rand_shape(2, 3, 4)
        zeros = tensor([0.0] * 24, shape=(2, 3, 4))
        lhs = math.fsum(p * q for p, q in zip(zeros.scatter_add(axis, index, src).data, y.data))
        rhs = math.fsum(p * q for p, q in zip(src.data, y.gather(axis, index).data))
        assert close(lhs, rhs, rel=1e-12)
        # 5 values sent to 4 or fewer positions, so some spots get more than one
        weights = tensor([0.3 * v - 3.5 for v in range(24)], shape=(2, 3, 4))
        gradcheck(lambda t, u: (t.scatter_add(axis, index, u) * weights).sum(), x, src)
        x.scatter_add(axis, index, src).sum().backward()
        assert index.grad == [0.0] * n

    # src made by another op and scattered twice: both grads add up and go on back to u
    def twice(t, u):
        s2 = u.tanh()
        return (t.scatter_add(1, [[[0, 2, 2, 1]], [[1, 1, 0, 0]]], s2).scatter_add(1, [[[2, 2, 0, 1]], [[0, 1, 2, 0]]], s2) * weights).sum()
    gradcheck(twice, x, rand_shape(2, 1, 4))

    # an embedding's backward: each row of the table gets the grads of every place its id was used
    table = rand_shape(5, 3)
    ids = [3, 0, 3, 1]
    w = rand_shape(4, 3)
    (table[ids] * w).sum().backward()
    zeros = tensor([0.0] * 15, shape=(5, 3))
    expected = zeros.scatter_add(0, [[i] * 3 for i in ids], w).data
    assert all(close(p, q) for p, q in zip(table.grad, expected))

    assert raises_with(lambda: a.scatter_add(1, [[2, 0], [1, 1]], tensor([[1.0], [2.0]])), ValueError, "src shaped like")
    assert raises_with(lambda: a.scatter_add(1, [[0], [1], [2]], tensor([[1.0], [2.0], [3.0]])), ValueError, "shaped like")
    assert raises_with(lambda: a.scatter_add(1, [[3], [0]], tensor([[1.0], [2.0]])), IndexError, "scatter_add position")
    assert raises_with(lambda: a.scatter_add(1, [[0.5], [0]], tensor([[1.0], [2.0]])), TypeError, "scatter_add needs whole-number")


def test_topk():
    # by hand, with a tie: the lower index comes first
    a = tensor([[1.0, 5.0, 2.0, 5.0], [7.0, 0.0, 3.0, -1.0]])
    v, i = a.topk(2)
    assert v.data == [5.0, 5.0, 7.0, 3.0] and i.data == [1, 3, 0, 2] and v.shape == i.shape == (2, 2)
    v, i = a.topk(3, largest=False)
    assert v.data == [1.0, 2.0, 5.0, -1.0, 0.0, 3.0] and i.data == [0, 2, 1, 3, 1, 2]
    v, i = a.topk(1, axis=0)
    assert v.data == [7.0, 5.0, 3.0, 5.0] and i.data == [1, 0, 1, 0] and v.shape == (1, 4)
    # k=1 is max and argmax
    assert a.topk(1)[0].data == a.max(axis=1, keepdim=True).data
    assert a.topk(1)[1].data == a.argmax(axis=1, keepdim=True).data

    # 3-d, every axis, against python's sorted on each column
    random.seed(64)
    x = rand_shape(2, 3, 4)
    for axis in [0, 1, 2]:
        size = x.shape[axis]
        for k in range(1, size + 1):
            for largest in [True, False]:
                v, i = x.topk(k, axis=axis, largest=largest)
                for spot in [(p, q, r) for p in range(v.shape[0]) for q in range(v.shape[1]) for r in range(v.shape[2])]:
                    column = []
                    for j in range(size):
                        rest = list(spot)
                        rest[axis] = j
                        column.append(x.get_element(*rest))
                    want = sorted(range(size), key=lambda j: column[j], reverse=largest)[spot[axis]]
                    assert i.get_element(*spot) == want
                    assert v.get_element(*spot) == column[want]
        weights = rand_shape(*[2 if d == axis else s for d, s in enumerate(x.shape)])
        gradcheck(lambda t: (t.topk(2, axis=axis)[0] * weights).sum(), x)
        v, i = x.topk(2, axis=axis)
        v.sum().backward()
        assert i.grad == [0.0] * len(i.data)
    assert x.topk(2, axis=-1)[1].data == x.topk(2, axis=2)[1].data

    assert raises_with(lambda: a.topk(0), ValueError, "1 <= k")
    assert raises_with(lambda: a.topk(5), ValueError, "1 <= k")
    assert raises_with(lambda: a.topk(3, axis=0), ValueError, "1 <= k")
    assert raises_with(lambda: a.topk(2.0), TypeError, "int k")
    assert raises_with(lambda: a.topk(True), TypeError, "int k")
    assert raises(lambda: a.topk(1, axis=2), IndexError)


def test_sort():
    # by hand, with ties: equal values keep their order both ways
    a = tensor([[3.0, 1.0, 2.0, 1.0], [0.0, -2.0, 5.0, 4.0]])
    v, i = a.sort()
    assert v.data == [1.0, 1.0, 2.0, 3.0, -2.0, 0.0, 4.0, 5.0] and i.data == [1, 3, 2, 0, 1, 0, 3, 2]
    assert v.shape == i.shape == (2, 4)
    v, i = a.sort(descending=True)
    assert v.data == [3.0, 2.0, 1.0, 1.0, 5.0, 4.0, 0.0, -2.0] and i.data == [0, 2, 1, 3, 2, 3, 0, 1]
    v, i = a.sort(axis=0)
    assert v.data == [0.0, -2.0, 2.0, 1.0, 3.0, 1.0, 5.0, 4.0] and i.data == [1, 1, 0, 0, 0, 0, 1, 1]
    assert a.argsort().data == a.sort()[1].data
    assert a.argsort(axis=0, descending=True).data == a.sort(axis=0, descending=True)[1].data

    # 3-d, every axis, both ways, against python's sorted on each column
    random.seed(87)
    x = rand_shape(2, 3, 4)
    for axis in [0, 1, 2, -1]:
        for descending in [False, True]:
            v, i = x.sort(axis, descending)
            assert v.shape == i.shape == x.shape
            for p in range(2):
                for q in range(3):
                    for r in range(4):
                        spot = [p, q, r]
                        column = []
                        for j in range(x.shape[axis]):
                            spot[axis] = j
                            column.append(x.get_element(*spot))
                        spot[axis] = (p, q, r)[axis]
                        want = sorted(range(len(column)), key=lambda j: column[j], reverse=descending)[spot[axis]]
                        assert i.get_element(p, q, r) == want and v.get_element(p, q, r) == column[want]
            # gather with the argsort is the sorted tensor, and sorting again changes nothing
            assert x.gather(axis, x.argsort(axis, descending)).data == v.data
            assert v.sort(axis, descending)[0].data == v.data

    # argsort of an argsort gives each value's rank
    r = tensor([30.0, 10.0, 40.0, 20.0])
    assert r.argsort().data == [1, 3, 0, 2] and tensor(r.argsort().data).argsort().data == [2, 0, 3, 1]
    # the middle value of each row
    assert a.sort()[0][:, 2].data == [2.0, 4.0]
    assert tensor(5.0).reshape(1).sort()[0].data == [5.0]

    # each value's grad goes back to where it came from
    b = tensor([2.0, 0.5, 1.0])
    (b.sort()[0] * tensor([1.0, 10.0, 100.0])).sum().backward()
    assert b.grad == [100.0, 1.0, 10.0]
    weights = rand_shape(2, 3, 4)
    for axis in [0, 1, 2]:
        gradcheck(lambda t: (t.sort(axis, descending=axis == 1)[0] * weights).sum(), x)
    v, i = x.sort()
    v.sum().backward()
    assert i.grad == [0.0] * 24

    assert raises(lambda: a.sort(axis=2), IndexError)
    assert raises(lambda: a.argsort(axis=-3), IndexError)



def test_concat():
    a = tensor([[1.0, 2.0], [3.0, 4.0]])
    b = tensor([[5.0, 6.0]])
    c = tensor([[7.0], [8.0]])
    assert concat([a, b]).data == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] and concat([a, b]).shape == (3, 2)
    assert concat([a, c], axis=1).data == [1.0, 2.0, 7.0, 3.0, 4.0, 8.0]
    assert concat([a, c], axis=-1).shape == (2, 3)
    assert concat([tensor([1.0]), tensor([2.0, 3.0])]).data == [1.0, 2.0, 3.0]

    x = tensor([float(v) for v in range(24)], shape=(2, 3, 4))
    y = tensor([100.0 + v for v in range(16)], shape=(2, 2, 4))
    z = concat([x, y], axis=1)
    assert z.shape == (2, 5, 4)
    for i in range(2):
        for j in range(5):
            for k in range(4):
                expected = x.get_element(i, j, k) if j < 3 else y.get_element(i, j - 3, k)
                assert z.get_element(i, j, k) == expected
    # concat undoes slicing
    assert concat([x[:, :1], x[:, 1:]], axis=1).data == x.data

    assert raises(lambda: concat([a, c]), ValueError)
    assert raises(lambda: concat([a, tensor([1.0, 2.0])]), ValueError)
    assert raises(lambda: concat([a, b], axis=2), IndexError)
    assert raises(lambda: concat([]), ValueError)

    # the same tensor twice gets both grads
    concat([b, b]).sum().backward()
    assert b.grad == [2.0, 2.0]

    weights = tensor([0.3 * v - 2.0 for v in range(40)], shape=(2, 5, 4))
    gradcheck(lambda p, q: (concat([p, q], axis=1) * weights).sum(), x, y)


def test_stack():
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    assert stack([a, b]).shape == (2, 2, 3)
    assert stack([a, b]).data == a.data + b.data
    assert stack([a, b], axis=1).shape == (2, 2, 3)
    assert stack([a, b], axis=1).data == [1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 4.0, 5.0, 6.0, 10.0, 11.0, 12.0]
    assert stack([a, b], axis=-1).shape == (2, 3, 2)
    assert stack([a, b], axis=2).data == [1.0, 7.0, 2.0, 8.0, 3.0, 9.0, 4.0, 10.0, 5.0, 11.0, 6.0, 12.0]

    # every axis, checked value by value: out[..., n, ...] is the n-th tensor
    random.seed(40)
    ts = [rand_tensor(2, 3) for _ in range(4)]
    for axis in [0, 1, 2, -1, -2, -3]:
        out = stack(ts, axis)
        k = axis % 3
        assert out.shape == (2, 3)[:k] + (4,) + (2, 3)[k:]
        for n, t in enumerate(ts):
            for i in range(2):
                for j in range(3):
                    index = [i, j]
                    index.insert(k, n)
                    assert out.get_element(*index) == t.get_element(i, j)

    # numbers stack into a vector, and indexing undoes stacking
    assert stack([tensor(1.5), tensor(-2.0), tensor(0.0)]).data == [1.5, -2.0, 0.0]
    assert stack([tensor(1.5), tensor(-2.0)]).shape == (2,)
    assert stack([a, b])[1].data == b.data and stack([a, b], axis=1)[:, 0].data == a.data

    # hidden states from each step of an rnn, stacked along time: (batch, time, hidden)
    cell = rnn_cell(3, 4)
    xs, h, hs = [rand_tensor(2, 3) for _ in range(5)], None, []
    for x in xs:
        h = cell(x, h)
        hs.append(h)
    assert stack(hs, axis=1).shape == (2, 5, 4)
    assert stack(hs, axis=1)[:, 4].data == h.data

    weights = tensor([0.3 * v - 2.0 for v in range(24)], shape=(2, 4, 3))
    gradcheck(lambda *t: (stack(t, axis=1) * weights).sum(), *ts)
    # the same tensor twice gets both grads
    c = tensor([1.0, 2.0])
    (stack([c, c]) * tensor([[1.0, 2.0], [3.0, 4.0]])).sum().backward()
    assert c.grad == [4.0, 6.0]

    # concat would refuse these too, but the message should say what stack needs
    try:
        stack([a, tensor([1.0, 2.0, 3.0])])
        assert False, "stack accepted different shapes"
    except ValueError as e:
        assert "same shape" in str(e)
    assert raises(lambda: stack([]), ValueError)
    assert raises(lambda: stack([a, b], axis=3), IndexError)
    assert raises(lambda: stack([a, b], axis=-4), IndexError)


def test_split_and_chunk():
    row = tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    assert [p.data for p in row.split(2)] == [[1.0, 2.0], [3.0, 4.0], [5.0]]
    assert [p.data for p in row.split(5)] == [row.data] == [p.data for p in row.split(9)]
    assert [p.data for p in row.split([1, 4])] == [[1.0], [2.0, 3.0, 4.0, 5.0]]
    assert [p.data for p in row.split((3, 0, 2))] == [[1.0, 2.0, 3.0], [], [4.0, 5.0]]
    assert isinstance(row.split(2), tuple)

    # 3-d along each axis: the pieces have the right shapes and concat gives x back
    x = tensor([float(v) for v in range(60)], shape=(3, 4, 5))
    for axis, size, shapes in ((0, 2, [(2, 4, 5), (1, 4, 5)]),
                               (1, 3, [(3, 3, 5), (3, 1, 5)]),
                               (2, [1, 3, 1], [(3, 4, 1), (3, 4, 3), (3, 4, 1)]),
                               (-1, 2, [(3, 4, 2), (3, 4, 2), (3, 4, 1)]),
                               (-3, [3], [(3, 4, 5)])):
        pieces = x.split(size, axis)
        assert [p.shape for p in pieces] == shapes, (axis, size)
        assert concat(pieces, axis).data == x.data
    a, b = x.split([2, 2], axis=1)
    assert a.data == x[:, :2].data and b.data == x[:, 2:].data

    # chunk: pieces of ceil(size / chunks), so there can be fewer than chunks
    six = tensor([float(v) for v in range(6)])
    assert [len(p.data) for p in six.chunk(3)] == [2, 2, 2]
    assert [len(p.data) for p in six.chunk(4)] == [2, 2, 2]
    assert [len(p.data) for p in six.chunk(5)] == [2, 2, 2]
    assert [len(p.data) for p in six.chunk(6)] == [1] * 6
    assert [len(p.data) for p in six.chunk(10)] == [1] * 6
    assert [len(p.data) for p in tensor([0.0] * 7).chunk(3)] == [3, 3, 1]
    assert [p.shape for p in x.chunk(2, axis=-1)] == [(3, 4, 3), (3, 4, 2)]
    # the q, k, v split of one big projection
    qkv = tensor([float(v) for v in range(18)], shape=(2, 9))
    q, k, v = qkv.chunk(3, axis=-1)
    assert q.data == qkv[:, 0:3].data and k.data == qkv[:, 3:6].data and v.data == qkv[:, 6:9].data

    for bad in (0, -1):
        assert raises(lambda: row.split(bad), ValueError), bad
        assert raises(lambda: row.chunk(bad), ValueError), bad
    for bad in ([2, 2], [2, 4], [6, -1]):
        assert raises(lambda: row.split(bad), ValueError), bad
    for axis in (3, -4):
        assert raises(lambda: x.split(2, axis), IndexError), axis
        assert raises(lambda: x.chunk(2, axis), IndexError), axis

    # backward: each piece sends its grad back to its own slice
    m = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    p, r = m.split([1, 2], axis=1)
    ((p * 10.0).sum() + (r * tensor([1.0, 2.0])).sum()).backward()
    assert m.grad == [10.0, 1.0, 2.0, 10.0, 1.0, 2.0]
    # distinct weights, so a gradient landing in the wrong position would show up
    w = [tensor([0.5 * v - 3.0 for v in range(3 * 4 * s)], shape=(3, 4, s)) for s in (2, 2, 1)]
    gradcheck(lambda t: sum(((piece * wi).sum() for piece, wi in zip(t.chunk(3, axis=2), w)), tensor(0.0)), x)


def test_log_softmax():
    logits = [[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0], [-5.0, -5.0, -5.0]]
    out = tensor(logits).log_softmax()
    for r, row in enumerate(logits):
        m = max(row)
        log_sum_exp = m + math.log(sum(math.exp(v - m) for v in row))
        for j, v in enumerate(row):
            assert close(out.data[r * 3 + j], v - log_sum_exp, abs_tol=1e-9), (r, j)
    # stays finite where log(softmax) would be log(0)
    assert out.data[5] == -2000.0

    x = tensor([[0.5, -0.3, 0.1], [2.0, 1.0, -1.0]])
    for a, b in zip(x.log_softmax().data, x.softmax().data):
        assert close(a, math.log(b))

    weights = tensor([[0.3, -1.0, 2.0], [1.5, 0.2, -0.7]])
    gradcheck(lambda t: (t.log_softmax() * weights).sum(), x)
    gradcheck(lambda t: (t.log_softmax() * tensor([0.5, 2.0, -1.0, 0.7])).sum(),
              tensor([0.1, -0.2, 0.3, 1.5]))


def test_nll_loss():
    logp = tensor([[-0.5, -1.0, -2.0], [-3.0, -0.1, -4.0]])
    assert close(logp.nll_loss([2, 1]).data[0], (2.0 + 0.1) / 2)
    assert logp.nll_loss(tensor([0, 0])).data == logp.nll_loss([0.0, 0.0]).data == [1.75]
    assert close(tensor([-0.2, -1.7]).nll_loss([1]).data[0], 1.7)

    # log_softmax + nll_loss is cross entropy with one-hot targets
    logits = [[0.3, -0.2, 0.5], [2.0, 0.1, -1.0], [1000.0, 0.0, -1000.0]]
    labels = [1, 0, 2]
    one_hot = [[1.0 if j == label else 0.0 for j in range(3)] for label in labels]
    loss = tensor(logits).log_softmax().nll_loss(labels).data[0]
    assert close(loss, ref_cross_entropy(logits, one_hot))
    assert close(loss, tensor(logits).cross_entropy_loss(tensor(one_hot)).data[0])

    # argmax output works as labels
    assert logp.nll_loss(logp.argmax(axis=1)).data == logp.nll_loss([0, 1]).data

    assert raises(lambda: logp.nll_loss([0]), ValueError)
    assert raises(lambda: logp.nll_loss([0, 3]), ValueError)
    assert raises(lambda: logp.nll_loss([0, -1]), ValueError)
    assert raises(lambda: logp.nll_loss([0, 1.5]), ValueError)

    x = tensor(logits[:2])
    gradcheck(lambda t: t.log_softmax().nll_loss([1, 0]), x)
    gradcheck(lambda t: (t * 2.0).nll_loss([2, 2]), x)


def test_nll_loss_label_smoothing():
    logp = tensor([[-0.5, -1.0, -2.0], [-3.0, -0.1, -4.0]])
    assert logp.nll_loss([2, 1], label_smoothing=0.0).data == logp.nll_loss([2, 1]).data
    # by hand: the target is 0.9 + 0.1/3 on the label and 0.1/3 on the others
    e = 0.1
    expected = -math.fsum([(1 - e) * -2.0 + e / 3 * -3.5, (1 - e) * -0.1 + e / 3 * -7.1]) / 2
    assert close(logp.nll_loss([2, 1], label_smoothing=e).data[0], expected)

    # after log_softmax it's cross entropy against the smoothed target
    logits = [[0.3, -0.2, 0.5, 1.0], [2.0, 0.1, -1.0, 0.0], [1000.0, 0.0, -1000.0, 3.0]]
    labels = [1, 0, 2]
    for e in [0.1, 0.25, 1.0]:
        smoothed = [[(1 - e) * (j == label) + e / 4 for j in range(4)] for label in labels]
        loss = tensor(logits).log_softmax().nll_loss(labels, label_smoothing=e).data[0]
        assert close(loss, ref_cross_entropy(logits, smoothed))
        assert close(loss, tensor(logits).cross_entropy_loss(tensor(smoothed)).data[0])
    # with e = 1 the target is uniform and the labels don't matter
    assert logp.nll_loss([0, 0], label_smoothing=1.0).data == logp.nll_loss([2, 1], label_smoothing=1.0).data

    # the lowest loss is when the model predicts the smoothed target itself: the grad is 0
    # there, and the loss is the target's entropy. one-hot targets would push on forever
    e, label = 0.2, 3
    target = [(1 - e) * (j == label) + e / 5 for j in range(5)]
    x = tensor([[math.log(q) for q in target]])
    loss = x.log_softmax().nll_loss([label], label_smoothing=e)
    loss.backward()
    assert close(loss.data[0], -math.fsum(q * math.log(q) for q in target))
    assert all(abs(g) < 1e-12 for g in x.grad)
    x.grad = [0.0] * 5
    x.log_softmax().nll_loss([label]).backward()
    assert close(x.grad[label], target[label] - 1)

    # a class with probability 0 only matters if the target gives it some weight
    logp = tensor([[0.0, float("-inf")]])
    assert logp.nll_loss([0]).data == [0.0]
    assert logp.nll_loss([0], label_smoothing=0.1).data == [float("inf")]
    assert logp.nll_loss([1], label_smoothing=1.0).data == [float("inf")]

    x = tensor(logits[:2])
    for e in [0.1, 0.6, 1.0]:
        gradcheck(lambda t: t.log_softmax().nll_loss([1, 3], label_smoothing=e), x)
        gradcheck(lambda t: (t * 2.0).nll_loss([2, 2], label_smoothing=e), x)

    for bad in [-0.1, 1.5, True, float("nan")]:
        assert raises_with(lambda: logp.nll_loss([0], label_smoothing=bad), ValueError, "label_smoothing")


def test_huber_loss():
    # errors 0.5, -2 and 2.5 with delta 1: 0.5^2 / 2, then 1 * (2 - 0.5) and 1 * (2.5 - 0.5)
    x, y = tensor([0.5, -2.0, 3.0]), tensor([0.0, 0.0, 0.5])
    loss = x.huber_loss(y)
    assert close(loss.data[0], (0.125 + 1.5 + 2.0) / 3)
    # each value's grad is its error clipped to [-delta, delta], over the number of values
    loss.backward()
    assert all(close(a, b) for a, b in zip(x.grad, [0.5 / 3, -1 / 3, 1 / 3]))
    assert y.grad == [0.0, 0.0, 0.0]

    def ref(xs, ys, delta):
        terms = []
        for a, b in zip(xs, ys):
            d = abs(a - b)
            terms.append(d * d / 2 if d <= delta else delta * (d - delta / 2))
        return math.fsum(terms) / len(terms)

    random.seed(25)
    for shape, delta in [((4,), 1.0), ((2, 3), 0.3), ((3, 2, 2), 2.5)]:
        x, y = rand_shape(*shape, low=-3, high=3), rand_shape(*shape, low=-3, high=3)
        assert close(x.huber_loss(y, delta).data[0], ref(x.data, y.data, delta))
        gradcheck(lambda a: a.huber_loss(y, delta), x)

    # a delta bigger than every error is half the mse; one smaller than every error is
    # delta times (mean absolute error - delta / 2)
    x, y = rand_shape(2, 5), rand_shape(2, 5)
    assert close(x.huber_loss(y, delta=10.0).data[0], x.mse_loss(y).data[0] / 2)
    mean_abs = math.fsum(abs(a - b) for a, b in zip(x.data, y.data)) / 10
    small = min(abs(a - b) for a, b in zip(x.data, y.data)) / 2
    assert close(x.huber_loss(y, delta=small).data[0], small * (mean_abs - small / 2))

    # at |d| = delta both pieces give delta^2 / 2, and the grad is delta from either side
    for d in [0.7, -0.7]:
        assert close(tensor([d]).huber_loss(tensor([0.0]), delta=0.7).data[0], 0.245)
        for side in [-1e-9, 1e-9]:
            x = tensor([d + side])
            x.huber_loss(tensor([0.0]), delta=0.7).backward()
            assert close(x.grad[0], math.copysign(0.7, d), rel=1e-8)

    # an outlier: mse's grad grows with the error, huber's stays at delta
    x, y = tensor([0.1, -0.2, 50.0]), tensor([0.0, 0.0, 0.0])
    x.mse_loss(y).backward()
    assert close(x.grad[2], 100 / 3)
    x.grad = [0.0] * 3
    x.huber_loss(y).backward()
    assert close(x.grad[2], 1 / 3) and close(x.grad[0], 0.1 / 3)

    assert raises_with(lambda: tensor([1.0, 2.0]).huber_loss(tensor([1.0])), ValueError, "Shape mismatch")
    for bad in [0.0, -1.0, True, float("nan")]:
        assert raises_with(lambda: tensor([1.0]).huber_loss(tensor([0.0]), delta=bad), ValueError, "delta")


def test_abs_and_l1_loss():
    x = tensor([[-2.5, 0.0, 3.0], [1e-9, -1e-9, -7.0]])
    a = x.abs()
    assert a.shape == (2, 3) and a.data == [2.5, 0.0, 3.0, 1e-9, 1e-9, 7.0]
    # the slope is the sign, and 0 at exactly 0
    (a * tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])).sum().backward()
    assert x.grad == [-1.0, 0.0, 3.0, 4.0, -5.0, -6.0]
    assert x.abs().abs().data == a.data and (-x).abs().data == a.data
    assert tensor(-4.0).abs().data == [4.0]
    random.seed(83)
    r = rand_shape(3, 4, low=-2, high=2)
    gradcheck(lambda t: (t.abs() * t).sum() + t.abs().mean(), r)

    # errors 0.5, -2 and 2.5: the mean of their sizes
    x, y = tensor([0.5, -2.0, 3.0]), tensor([0.0, 0.0, 0.5])
    loss = x.l1_loss(y)
    assert loss.shape == () and close(loss.data[0], 5.0 / 3)
    # each value's grad is the sign of its error over the number of values, however big the
    # error; the target gets the opposite
    loss.backward()
    assert all(close(g, e) for g, e in zip(x.grad, [1 / 3, -1 / 3, 1 / 3]))
    assert all(close(g, e) for g, e in zip(y.grad, [-1 / 3, 1 / 3, -1 / 3]))

    for shape in [(4,), (2, 3), (3, 2, 2)]:
        x, y = rand_shape(*shape, low=-3, high=3), rand_shape(*shape, low=-3, high=3)
        n = len(x.data)
        assert close(x.l1_loss(y).data[0], math.fsum(abs(p - q) for p, q in zip(x.data, y.data)) / n)
        gradcheck(lambda p, q: p.l1_loss(q), x, y)
        # huber with a delta smaller than every error is delta * (l1 - delta / 2)
        small = min(abs(p - q) for p, q in zip(x.data, y.data)) / 2
        assert close(x.huber_loss(y, delta=small).data[0], small * (x.l1_loss(y).data[0] - small / 2))

    # an outlier pushes no harder than any other value
    x = tensor([0.1, -0.2, 50.0])
    x.l1_loss(tensor([0.0, 0.0, 0.0])).backward()
    assert all(close(g, e) for g, e in zip(x.grad, [1 / 3, -1 / 3, 1 / 3]))
    assert tensor([1.0, 2.0]).l1_loss(tensor([1.0, 2.0])).data == [0.0]

    assert raises_with(lambda: tensor([1.0, 2.0]).l1_loss(tensor([1.0])), ValueError, "Shape mismatch")
    assert raises_with(lambda: tensor([[1.0, 2.0]]).l1_loss(tensor([1.0, 2.0])), ValueError, "Shape mismatch")


def test_kl_div():
    def ref(logits, targets):
        total = []
        for row, t in zip(logits, targets):
            m = max(row)
            lse = m + math.log(math.fsum(math.exp(v - m) for v in row))
            total += [p * (math.log(p) - (v - lse)) for v, p in zip(row, t) if p > 0]
        return math.fsum(total) / len(logits)

    logits = [[0.3, -0.2, 0.5], [2.0, 0.1, -1.0], [1000.0, 0.0, -1000.0]]
    targets = [[0.2, 0.5, 0.3], [0.0, 0.25, 0.75], [1.0, 0.0, 0.0]]
    loss = tensor(logits).log_softmax().kl_div(tensor(targets))
    assert loss.shape == () and close(loss.data[0], ref(logits, targets))
    # by hand: q = (0.5, 0.5) against p = (1, 0) is 1 * (log 1 - log 0.5) = log 2
    assert close(tensor([math.log(0.5)] * 2).kl_div(tensor([1.0, 0.0])).data[0], math.log(2))

    # it's cross entropy against p minus the entropy of p
    entropy = -math.fsum(p * math.log(p) for row in targets for p in row if p > 0) / 3
    ce = tensor(logits).cross_entropy_loss(tensor(targets)).data[0]
    assert close(loss.data[0], ce - entropy)

    # 0 when q = p, with no grad there, and positive otherwise
    x = tensor([[math.log(p) for p in [0.1, 0.6, 0.3]]])
    loss = x.log_softmax().kl_div(tensor([[0.1, 0.6, 0.3]]))
    loss.backward()
    assert abs(loss.data[0]) < 1e-12 and all(abs(g) < 1e-12 for g in x.grad)
    random.seed(30)
    for _ in range(20):
        z = rand_shape(2, 4, low=-3, high=3)
        p = rand_shape(2, 4, low=-3, high=3).softmax()
        assert z.log_softmax().kl_div(p).data[0] > 0
    # not symmetric
    p, q = [0.9, 0.1], [0.5, 0.5]
    p_q = tensor([math.log(v) for v in q]).kl_div(tensor(p)).data[0]
    q_p = tensor([math.log(v) for v in p]).kl_div(tensor(q)).data[0]
    assert close(p_q, 0.9 * math.log(1.8) + 0.1 * math.log(0.2)) and close(q_p, 0.5 * math.log(5 / 9) + 0.5 * math.log(5))
    assert not close(p_q, q_p)

    # each log q gets -p/rows, and the target gets nothing
    logq, p = tensor([[-1.0, -0.5], [-2.0, -0.2]]), tensor([[0.25, 0.75], [1.0, 0.0]])
    logq.kl_div(p).backward()
    assert logq.grad == [-0.125, -0.375, -0.5, 0.0] and p.grad == [0.0] * 4
    gradcheck(lambda t: t.log_softmax().kl_div(tensor(targets[:2])), tensor(logits[:2]))
    # one input used twice: the grads add up
    gradcheck(lambda t: t.kl_div(p) + t.kl_div(tensor([[0.5, 0.5], [0.1, 0.9]])), logq)

    # a class with p = 0 doesn't count even if q gives it 0, but one with p > 0 does
    inf = float("inf")
    assert close(tensor([0.0, -inf]).kl_div(tensor([1.0, 0.0])).data[0], 0.0)
    assert tensor([0.0, -inf]).kl_div(tensor([0.5, 0.5])).data == [inf]

    assert raises_with(lambda: tensor([[0.0, 0.0]]).kl_div(tensor([1.0, 0.0])), ValueError, "Shape mismatch")
    assert raises_with(lambda: tensor([0.0, 0.0]).kl_div(tensor([1.5, -0.5])), ValueError, "probabilities")
    assert raises_with(lambda: tensor([0.0, 0.0]).kl_div(tensor([0.5, 0.6])), ValueError, "probabilities")
    assert raises_with(lambda: tensor([[0.0, 0.0], [0.0, 0.0]]).kl_div(tensor([[0.5, 0.5], [0.2, 0.2]])), ValueError, "probabilities")


def test_binary_cross_entropy_with_logits():
    def ref(xs, ts):
        total = 0.0
        for x, t in zip(xs, ts):
            p = ref_sigmoid(x)
            total -= t * math.log(p) + (1 - t) * math.log(1 - p)
        return total / len(xs)

    xs, ts = [-2.0, -0.3, 0.0, 0.8, 3.0], [0.0, 1.0, 1.0, 0.0, 1.0]
    loss = tensor(xs).binary_cross_entropy_with_logits(tensor(ts)).data[0]
    assert close(loss, ref(xs, ts))
    assert close(tensor([0.0]).binary_cross_entropy_with_logits(tensor([1.0])).data[0], math.log(2))
    soft = tensor([[0.5, -1.0], [2.0, 0.1]]).binary_cross_entropy_with_logits(tensor([[0.2, 0.7], [0.9, 0.5]]))
    assert close(soft.data[0], ref([0.5, -1.0, 2.0, 0.1], [0.2, 0.7, 0.9, 0.5]))

    # confidently wrong: log(sigmoid(-1000)) would be log(0), here the loss is just 1000
    big = tensor([-1000.0, 1000.0]).binary_cross_entropy_with_logits(tensor([1.0, 0.0]))
    assert close(big.data[0], 1000.0)
    right = tensor([-1000.0, 1000.0]).binary_cross_entropy_with_logits(tensor([0.0, 1.0]))
    assert right.data[0] == 0.0

    assert raises(lambda: tensor([1.0, 2.0]).binary_cross_entropy_with_logits(tensor([1.0])), ValueError)

    targets = tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.3]])
    gradcheck(lambda t: t.binary_cross_entropy_with_logits(targets),
              tensor([[-2.0, -0.3, 0.4], [0.8, 3.0, -1.2]]))


def test_accuracy():
    scores = tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 0.5], [0.2, 0.1, 0.9], [1.0, 1.0, 0.0]])
    assert scores.accuracy([1, 0, 2, 0]) == 1.0
    assert scores.accuracy([1, 0, 0, 1]) == 0.5
    assert scores.accuracy(tensor([0, 1, 0, 1])) == 0.0
    # same answer from logits and from probabilities
    assert scores.softmax().accuracy([1, 2, 2, 0]) == scores.accuracy([1, 2, 2, 0]) == 0.75
    assert tensor([0.3, 0.9]).accuracy([1]) == 1.0
    assert raises(lambda: scores.accuracy([1, 0]), ValueError)


def test_parameters_found_automatically():
    random.seed(6)
    layer = linear(3, 2)
    assert layer.parameters() == [layer.w, layer.b]

    mlp = MLP([3, 4, 1], dropout_p=0.5)
    assert mlp.parameters() == [mlp.layers[0].w, mlp.layers[0].b, mlp.layers[1].w, mlp.layers[1].b]
    assert dropout(0.5).parameters() == []

    # a custom module only stores its tensors and layers
    class scaled_linear(module):
        def __init__(self):
            super().__init__()
            self.scale = tensor([2.0])
            self.inner = linear(3, 2)

        def __call__(self, x):
            return self.inner(x) * self.scale

    custom = scaled_linear()
    assert custom.parameters() == [custom.scale, custom.inner.w, custom.inner.b]

    # a layer used twice is listed once
    shared = linear(2, 2)
    assert sequential(shared, shared).parameters() == [shared.w, shared.b]


def test_sequential():
    random.seed(7)
    first, second = linear(3, 4), linear(4, 2)
    drop = dropout(0.5)
    model = sequential(first, lambda x: x.relu(), drop, second)
    assert model.parameters() == [first.w, first.b, second.w, second.b]

    x = tensor([[0.5, -1.0, 2.0], [1.0, 0.3, -0.2]])
    model.eval()
    assert not drop.training
    assert model(x).data == second(first(x).relu()).data
    model.train()
    assert drop.training

    model.eval()
    y = tensor([[1.0, 0.0], [0.0, 1.0]])
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())

    model.train()
    opt = SGD(model.parameters(), lr=0.1)
    losses = []
    for _ in range(30):
        loss = sequential(first, lambda x: x.relu(), second)(x).mse_loss(y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.data[0])
    assert losses[-1] < losses[0]


def test_sgd_momentum_and_weight_decay():
    # one weight, gradient fixed at 1: velocity goes 1, 1.9, 2.71
    w = tensor([0.0])
    opt = SGD([w], lr=0.1, momentum=0.9)
    expected, v = 0.0, 0.0
    for _ in range(3):
        w.grad = [1.0]
        opt.step()
        v = 0.9 * v + 1.0
        expected -= 0.1 * v
        assert close(w.data[0], expected)
    assert close(opt.velocity[0][0], 2.71)

    # with no gradient, weight decay alone shrinks the weight by (1 - lr * wd) each step
    w = tensor([2.0, -4.0])
    opt = SGD([w], lr=0.1, weight_decay=0.5)
    for _ in range(4):
        opt.zero_grad()
        opt.step()
    assert close(w.data[0], 2.0 * 0.95 ** 4) and close(w.data[1], -4.0 * 0.95 ** 4)

    # defaults are plain sgd
    w = tensor([1.0])
    w.grad = [3.0]
    SGD([w], lr=0.1).step()
    assert close(w.data[0], 0.7)

    assert raises(lambda: SGD([w], momentum=1.0), ValueError)
    assert raises(lambda: SGD([w], weight_decay=-0.1), ValueError)

    # momentum gets further than plain sgd on a long, shallow slope: f(w) = 0.01 * w^2
    finals = []
    for momentum in [0.0, 0.9]:
        w = tensor([10.0])
        opt = SGD([w], lr=0.5, momentum=momentum)
        for _ in range(50):
            opt.zero_grad()
            ((w * w) * 0.01).sum().backward()
            opt.step()
        finals.append(abs(w.data[0]))
    assert finals[1] < finals[0]


def test_sgd_nesterov():
    # gradient fixed at 1: v goes 1, 1.9, 2.71, and each step is 1 + 0.9 v
    w = tensor([0.0])
    opt = SGD([w], lr=0.1, momentum=0.9, nesterov=True)
    expected, v = 0.0, 0.0
    for _ in range(3):
        w.grad = [1.0]
        opt.step()
        v = 0.9 * v + 1.0
        expected -= 0.1 * (1.0 + 0.9 * v)
        assert close(w.data[0], expected)
    assert close(w.data[0], -0.1 * (1.9 + 2.71 + 3.439))

    # it follows the look-ahead points w + m v of Sutskever et al.'s form, which takes the
    # gradient there: on f(w) = a w^2 / 2 the gradient at any point is a times the point
    a, lr, m = 0.7, 0.3, 0.9
    w = tensor([5.0])
    opt = SGD([w], lr=lr, momentum=m, nesterov=True)
    ws, vs = 5.0, 0.0
    for _ in range(10):
        opt.zero_grad()
        ((w * w) * (a / 2)).sum().backward()
        opt.step()
        vs = m * vs - lr * a * (ws + m * vs)
        ws += vs
        assert close(w.data[0], ws + m * vs, rel=1e-12, abs_tol=1e-12)

    # weight decay goes into g first, as without nesterov
    w = tensor([2.0])
    w.grad = [0.5]
    SGD([w], lr=0.1, momentum=0.9, weight_decay=0.25, nesterov=True).step()
    g = 0.5 + 0.25 * 2.0
    assert close(w.data[0], 2.0 - 0.1 * (g + 0.9 * g))

    # on f(w) = w^2 / 2 with lr 0.5 it brakes in time and settles where plain momentum is
    # still swinging. with lr 1.5 its steps are too big and it blows up where plain
    # momentum doesn't, so it isn't better everywhere
    def final(lr, nesterov):
        w = tensor([10.0])
        opt = SGD([w], lr=lr, momentum=0.9, nesterov=nesterov)
        for _ in range(60):
            opt.zero_grad()
            ((w * w) * 0.5).sum().backward()
            opt.step()
        return abs(w.data[0])
    assert final(0.5, True) < 1e-8 and final(0.5, False) > 0.1
    assert final(1.5, True) > 1e6 and final(1.5, False) < 1.0

    assert raises(lambda: SGD([w], lr=0.1, nesterov=True), ValueError)


def test_adagrad():
    # steady gradient of 1: after t steps s = t, so step t moves lr / sqrt(t)
    w = tensor([0.0])
    opt = Adagrad([w], lr=0.1)
    expected = 0.0
    for t in range(1, 6):
        w.grad = [1.0]
        opt.step()
        expected -= 0.1 / t ** 0.5
        assert close(w.data[0], expected)
    assert opt.sum_sq == [[5.0]]

    # every weight gets its own scale: gradients of 0.01 and 100 give the same steps
    w = tensor([0.0, 0.0])
    opt = Adagrad([w], lr=0.1)
    for _ in range(3):
        w.grad = [0.01, 100.0]
        opt.step()
    # (equal up to eps, which is 1e-8 of sqrt(s) for the small gradient)
    assert close(w.data[0], w.data[1], rel=1e-6) and close(w.data[1], -0.1 * (1 + 2 ** -0.5 + 3 ** -0.5))

    # a weight that gets its first gradient late takes a full lr step, while one that got a
    # gradient every step is down to lr / sqrt(10). a zero gradient doesn't move a weight
    w = tensor([0.0, 0.0])
    opt = Adagrad([w], lr=0.1)
    for t in range(10):
        before = w.data[:]
        w.grad = [1.0, 1.0 if t == 9 else 0.0]
        opt.step()
        if t < 9:
            assert w.data[1] == 0.0
    assert close(before[0] - w.data[0], 0.1 / 10 ** 0.5) and close(before[1] - w.data[1], 0.1)

    # eps is added after the square root, so a gradient as small as eps moves only lr / 2
    w = tensor([0.0])
    w.grad = [1e-10]
    Adagrad([w], lr=0.1).step()
    assert close(w.data[0], -0.05)

    assert raises(lambda: Adagrad([w], eps=0.0), ValueError)


def test_rmsprop():
    # steady gradient g: after t steps v = (1 - alpha^t) * g^2. v starts at 0, so the first
    # step is lr / sqrt(1 - alpha) = 10 * lr, and later steps come down toward lr
    w = tensor([0.0])
    opt = RMSprop([w], lr=0.01)
    expected = 0.0
    for t in range(1, 6):
        w.grad = [2.0]
        opt.step()
        expected -= 0.01 * 2.0 / ((1 - 0.99 ** t) ** 0.5 * 2.0 + 1e-8)
        assert close(w.data[0], expected)
        if t == 1:
            assert close(w.data[0], -0.1, rel=1e-6)
    assert close(opt.v[0][0], (1 - 0.99 ** 5) * 4.0)

    # every weight gets its own scale: gradients of 0.01 and 100 give the same steps
    w = tensor([0.0, 0.0])
    opt = RMSprop([w], lr=0.01, alpha=0.9)
    for _ in range(3):
        w.grad = [0.01, 100.0]
        opt.step()
    assert close(w.data[0], w.data[1], rel=1e-4)

    # after gradients of 10 for 100 steps and then 1 for 1000, RMSprop has forgotten the big
    # ones and steps about lr again. Adagrad still divides by sqrt(100 * 10^2 + 1000)
    a, b = tensor([0.0]), tensor([0.0])
    adagrad, rmsprop = Adagrad([a], lr=0.01), RMSprop([b], lr=0.01)
    for t in range(1100):
        before = a.data[0], b.data[0]
        a.grad = b.grad = [10.0 if t < 100 else 1.0]
        adagrad.step()
        rmsprop.step()
    assert close(before[0] - a.data[0], 0.01 / 11000 ** 0.5)
    assert abs((before[1] - b.data[0]) - 0.01) < 1e-4

    # both train a small network
    random.seed(10)
    x, y = rand_tensor(8, 3), rand_tensor(8, 1)
    for opt_class, lr in [(Adagrad, 0.1), (RMSprop, 0.01)]:
        random.seed(11)
        model = MLP([3, 8, 1])
        opt = opt_class(model.parameters(), lr=lr)
        first = model(x).mse_loss(y).data[0]
        for _ in range(100):
            loss = model(x).mse_loss(y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert model(x).mse_loss(y).data[0] < 0.05 * first

    assert raises(lambda: RMSprop([w], alpha=1.0), ValueError)
    assert raises(lambda: RMSprop([w], alpha=-0.1), ValueError)
    assert raises(lambda: RMSprop([w], eps=0.0), ValueError)


def test_lion():
    # by hand: the first step's update is sign((1 - beta1) * g), so every weight moves by
    # exactly lr whatever the gradient's size, and a zero gradient doesn't move it
    w = tensor([1.0, 1.0, 1.0, 1.0])
    w.grad = [0.001, -50.0, 0.0, 3.0]
    opt = Lion([w], lr=0.1)
    opt.step()
    assert w.data == [1.0 - 0.1, 1.0 + 0.1, 1.0, 1.0 - 0.1]
    assert all(close(a, b) for a, b in zip(opt.m[0], [0.01 * g for g in [0.001, -50.0, 0.0, 3.0]]))

    # several steps with weight decay against the formula written out again
    w = tensor([0.0])
    opt = Lion([w], lr=0.01, beta1=0.9, beta2=0.99, weight_decay=0.5)
    ref_w, ref_m = 0.0, 0.0
    for g in [5.0, -1.0, -1.0, -1.0, 0.2]:
        w.grad = [g]
        opt.step()
        u = 0.9 * ref_m + 0.1 * g
        ref_w = ref_w * (1 - 0.01 * 0.5) - 0.01 * (1 if u > 0 else -1 if u < 0 else 0)
        ref_m = 0.99 * ref_m + 0.01 * g
        assert close(w.data[0], ref_w) and close(opt.m[0][0], ref_m)

    # the momentum decides when the new gradient is small: m from three gradients of +1,
    # then a gradient of -0.1 still steps the weight down (positive update)
    w = tensor([0.0])
    opt = Lion([w], lr=0.01)
    for g in [1.0, 1.0, 1.0, -0.1]:
        w.grad = [g]
        opt.step()
    assert close(w.data[0], -0.04)

    # with no gradient only the decay acts
    w = tensor([2.0, -4.0])
    opt = Lion([w], lr=0.1, weight_decay=0.5)
    for _ in range(3):
        opt.zero_grad()
        opt.step()
    assert close(w.data[0], 2.0 * 0.95 ** 3) and close(w.data[1], -4.0 * 0.95 ** 3)

    # it trains: fitting y = 3x, the slope climbs exactly 0.01 a step and reaches 3 at step
    # 300, then overshoots to about 3.8 because m (beta2 = 0.99) is slow to turn, and
    # settles at 3 within a step of lr
    random.seed(66)
    xs = [random.uniform(-1, 1) for _ in range(20)]
    x, y = tensor(xs), tensor([3.0 * v for v in xs])
    k = tensor([0.0])
    opt = Lion([k], lr=0.01)
    highest = 0.0
    for _ in range(800):
        opt.zero_grad()
        (x * k.expand((20,))).mse_loss(y).backward()
        opt.step()
        highest = max(highest, k.data[0])
    assert highest > 3.5 and abs(k.data[0] - 3.0) <= 0.011

    assert raises_with(lambda: Lion([w], beta1=1.0), ValueError, "beta1")
    assert raises_with(lambda: Lion([w], beta2=-0.1), ValueError, "beta1")
    assert raises_with(lambda: Lion([w], weight_decay=-1), ValueError, "weight_decay")


def test_ema():
    # by hand with decay 0.5: the average starts at the weights, then halves the gap each update
    layer = linear(2, 1)
    layer.w.data, layer.b.data = [1.0, 2.0], [0.0]
    ema = EMA(layer, decay=0.5)
    layer.w.data[:], layer.b.data[:] = [3.0, 2.0], [4.0]
    ema.update()
    assert ema.average == {"w": [2.0, 2.0], "b": [2.0]}
    layer.w.data[:], layer.b.data[:] = [3.0, 0.0], [4.0]
    ema.update()
    assert ema.average == {"w": [2.5, 1.0], "b": [3.0]}

    # inside averaged() the model computes with the average, afterwards with the trained
    # weights again, exactly, also when the body raises
    x = tensor([[1.0, 1.0]])
    with ema.averaged() as m:
        assert m is layer and layer.w.data == [2.5, 1.0] and layer(x).data == [6.5]
    assert layer.w.data == [3.0, 0.0] and layer.b.data == [4.0]
    try:
        with ema.averaged():
            raise KeyError("stop")
    except KeyError:
        pass
    assert layer.w.data == [3.0, 0.0] and layer.b.data == [4.0]
    def nested():
        with ema.averaged():
            with ema.averaged():
                pass
    assert raises_with(nested, RuntimeError, "already")
    assert layer.w.data == [3.0, 0.0]

    # an optimizer made before still updates the same tensors
    opt = SGD(layer.parameters(), lr=0.1)
    with ema.averaged():
        pass
    layer.w.grad = [1.0, 1.0]
    opt.step()
    assert layer.w.data == [2.9, -0.1]

    # buffers aren't averaged: the averaged model uses the current running stats
    random.seed(67)
    net = sequential(linear(3, 4), batch_norm(4))
    ema = EMA(net, decay=0.9)
    assert sorted(ema.average) == sorted(name for name, _ in net.named_parameters())
    net(rand_shape(5, 3))
    ema.update()
    stats = [b.data[:] for _, b in net.named_buffers()]
    with ema.averaged():
        assert [b.data for _, b in net.named_buffers()] == stats

    # on noisy gradients the average lands closer to the answer than the last weights:
    # fitting k to 2 with gradient 2 (k - 2) + noise, lr 0.1, decay 0.95
    k = tensor([0.0])
    holder = module()
    holder.k = k
    opt, ema = SGD([k], lr=0.1), EMA(holder, decay=0.95)
    rng = random.Random(5)
    for _ in range(300):
        k.grad = [2 * (k.data[0] - 2.0) + rng.gauss(0, 4)]
        opt.step()
        ema.update()
    assert abs(ema.average["k"][0] - 2.0) < 0.5 * abs(k.data[0] - 2.0)

    assert raises_with(lambda: EMA(layer, decay=1.0), ValueError, "decay")
    assert raises_with(lambda: EMA(layer, decay=-0.1), ValueError, "decay")


def test_adamw():
    # one step by hand: shrink 1.0 by (1 - 0.1 * 0.5), then the first Adam step moves
    # by lr * g / (|g| + eps), which is almost exactly lr
    w = tensor([1.0])
    w.grad = [2.0]
    AdamW([w], lr=0.1, weight_decay=0.5).step()
    assert close(w.data[0], 0.95 - 0.1 * 2.0 / (2.0 + 1e-8))

    # with no gradient, only the decay acts
    w = tensor([2.0, -4.0])
    opt = AdamW([w], lr=0.1, weight_decay=0.5)
    for _ in range(4):
        opt.zero_grad()
        opt.step()
    assert close(w.data[0], 2.0 * 0.95 ** 4) and close(w.data[1], -4.0 * 0.95 ** 4)

    # decoupled: the decay is the same whatever the gradient's size. with L2 in the
    # gradient, Adam would divide it away and a big gradient would hide the decay
    moved = []
    for g in [1.0, 1000.0]:
        a, b = tensor([1.0]), tensor([1.0])
        a.grad, b.grad = [g], [g]
        AdamW([a], lr=0.1, weight_decay=0.5).step()
        AdamW([b], lr=0.1, weight_decay=0.0).step()
        moved.append(b.data[0] - a.data[0])
    assert close(moved[0], moved[1]) and close(moved[0], 0.05)

    # weight_decay=0 is exactly Adam
    random.seed(8)
    x, y = rand_tensor(4, 3), rand_tensor(4, 1)
    finals = []
    for opt_class in [Adam, lambda params, lr: AdamW(params, lr, weight_decay=0.0)]:
        random.seed(9)
        model = MLP([3, 4, 1])
        opt = opt_class(model.parameters(), lr=0.05)
        for _ in range(10):
            loss = model(x).mse_loss(y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        finals.append([v for p in model.parameters() for v in p.data])
    assert finals[0] == finals[1]

    assert raises(lambda: AdamW([w], weight_decay=-1.0), ValueError)


def test_clip_grad_norm():
    # gradients (3, 4) and (12,) make one vector of length 13
    a, b = tensor([1.0, 1.0]), tensor([1.0])
    a.grad, b.grad = [3.0, 4.0], [12.0]
    assert close(clip_grad_norm([a, b], max_norm=6.5), 13.0)
    assert close(a.grad[0], 1.5) and close(a.grad[1], 2.0) and close(b.grad[0], 6.0)
    new_norm = sum(g * g for g in a.grad + b.grad) ** 0.5
    assert close(new_norm, 6.5)

    # under the limit nothing changes
    a.grad = [0.3, 0.4]
    b.grad = [0.0]
    assert close(clip_grad_norm([a, b], max_norm=1.0), 0.5)
    assert a.grad == [0.3, 0.4] and b.grad == [0.0]

    # works on a model after backward, and the next step uses the clipped grads
    random.seed(10)
    model = MLP([3, 4, 1])
    x, y = rand_tensor(4, 3), tensor([[100.0], [-100.0], [100.0], [-100.0]])
    model(x).mse_loss(y).backward()
    before = clip_grad_norm(model.parameters(), max_norm=1.0)
    assert before > 1.0
    after = sum(g * g for p in model.parameters() for g in p.grad) ** 0.5
    assert close(after, 1.0)

    assert raises(lambda: clip_grad_norm([a], max_norm=0.0), ValueError)


def test_lr_schedules():
    # step: halve every 3 epochs
    opt = SGD([tensor([0.0])], lr=0.1)
    sched = StepLR(opt, step_size=3, gamma=0.5)
    lrs = [opt.lr]
    for _ in range(9):
        sched.step()
        lrs.append(opt.lr)
    for epoch, lr in enumerate(lrs):
        assert close(lr, 0.1 * 0.5 ** (epoch // 3))
    assert close(lrs[2], 0.1) and close(lrs[3], 0.05) and close(lrs[9], 0.0125)

    # cosine: compare every epoch against math.cos, then check it stays at eta_min
    opt = Adam([tensor([0.0])], lr=0.2)
    sched = CosineAnnealingLR(opt, T_max=100, eta_min=0.01)
    assert close(opt.lr, 0.2)
    for epoch in range(1, 101):
        sched.step()
        expected = 0.01 + (0.2 - 0.01) * (1 + math.cos(math.pi * epoch / 100)) / 2
        assert close(opt.lr, expected)
        if epoch == 50:
            assert close(opt.lr, (0.2 + 0.01) / 2)
    assert close(opt.lr, 0.01)
    for _ in range(5):
        sched.step()
        assert close(opt.lr, 0.01)

    # the optimizer steps with the scheduled lr
    w = tensor([0.0])
    opt = SGD([w], lr=0.1)
    sched = StepLR(opt, step_size=1, gamma=0.5)
    for _ in range(3):
        w.grad = [1.0]
        opt.step()
        sched.step()
    assert close(w.data[0], -(0.1 + 0.05 + 0.025))

    assert raises(lambda: StepLR(opt, step_size=0), ValueError)
    assert raises(lambda: StepLR(opt, step_size=2.5), ValueError)
    assert raises(lambda: StepLR(opt, step_size=2, gamma=0.0), ValueError)
    assert raises(lambda: CosineAnnealingLR(opt, T_max=0), ValueError)
    assert raises(lambda: CosineAnnealingLR(opt, T_max=10, eta_min=-0.1), ValueError)


def test_linear_warmup():
    def lrs_over(opt, sched, epochs):
        lrs = [opt.lr]
        for _ in range(epochs):
            sched.step()
            lrs.append(opt.lr)
        return lrs

    # 3 warmup steps from 0.4: equal steps of 0.1 up to 0.4, then it stays there.
    # the small lr is set as soon as the warmup is made, so epoch 0 uses it
    opt = SGD([tensor([0.0])], lr=0.4)
    sched = LinearWarmup(opt, 3)
    assert close(opt.lr, 0.1) and sched.base_lr == 0.4
    for got, want in zip(lrs_over(opt, sched, 6), [0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.4]):
        assert close(got, want)

    # then cosine, starting from its own epoch 0 once the warmup is done
    opt = Adam([tensor([0.0])], lr=1.0)
    sched = LinearWarmup(opt, 2, after=CosineAnnealingLR(opt, T_max=4, eta_min=0.1))
    cosine = [0.1 + 0.9 * (1 + math.cos(math.pi * e / 4)) / 2 for e in range(5)]
    for got, want in zip(lrs_over(opt, sched, 8), [1 / 3, 2 / 3] + cosine + [0.1, 0.1]):
        assert close(got, want)

    # and StepLR the same way
    opt = SGD([tensor([0.0])], lr=0.8)
    sched = LinearWarmup(opt, 1, after=StepLR(opt, step_size=2, gamma=0.5))
    for got, want in zip(lrs_over(opt, sched, 5), [0.4, 0.8, 0.8, 0.4, 0.4, 0.2]):
        assert close(got, want)

    # the optimizer steps with the warmed-up lr from the first step on
    w = tensor([0.0])
    opt = SGD([w], lr=0.3)
    sched = LinearWarmup(opt, 2)
    for _ in range(4):
        w.grad = [1.0]
        opt.step()
        sched.step()
    assert close(w.data[0], -(0.1 + 0.2 + 0.3 + 0.3))

    # RMSprop's first step is 10 * lr, because its average of squared gradients starts at
    # 0. with 9 warmup steps the first step is lr instead
    w = tensor([0.0])
    opt = RMSprop([w], lr=0.01)
    LinearWarmup(opt, 9)
    w.grad = [5.0]
    opt.step()
    assert close(w.data[0], -0.01, rel=1e-6)

    other = SGD([tensor([0.0])], lr=0.1)
    assert raises(lambda: LinearWarmup(opt, 0), ValueError)
    assert raises(lambda: LinearWarmup(opt, 2.5), ValueError)
    assert raises(lambda: LinearWarmup(opt, True), ValueError)
    assert raises(lambda: LinearWarmup(opt, 3, after=StepLR(other, step_size=2)), ValueError)
    assert raises(lambda: LinearWarmup(opt, 3, after=lambda epoch: 0.1), ValueError)


def test_reduce_lr_on_plateau():
    def lrs(values, **kwargs):
        opt = SGD([tensor([0.0])], lr=1.0)
        schedule = ReduceLROnPlateau(opt, **kwargs)
        out = []
        for v in values:
            schedule.step(v)
            out.append(opt.lr)
        return out

    # patience 2: two epochs without a better value are allowed, the third halves the lr,
    # and the count starts over
    values = [5, 4, 4, 4.5, 4, 3, 3, 3, 3, 3]
    assert lrs(values, factor=0.5, patience=2, threshold=0.0) == [1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25]
    # with patience 0 every epoch that isn't better drops it. the first value is always the
    # best so far, even with threshold 0
    assert lrs([3, 2, 2, 5, 1], factor=0.5, patience=0, threshold=0.0) == [1, 1, 0.5, 0.25, 0.25]
    assert lrs([3], patience=0) == [1.0]

    # threshold 0.1: after 10, only values below 9 count as better
    assert lrs([10, 9.5, 9.2], factor=0.5, patience=1, threshold=0.1) == [1, 1, 0.5]
    assert lrs([10, 9.5, 8.9, 8.5], factor=0.5, patience=1, threshold=0.1) == [1, 1, 1, 1]
    # with a negative best it still has to go down: after -10, only values below -11 count
    assert lrs([-10, -9.5, -10.5], factor=0.5, patience=1, threshold=0.1) == [1, 1, 0.5]
    assert lrs([-10, -11.5], factor=0.5, patience=0, threshold=0.1) == [1, 1]

    # never below min_lr, and the default factor is 0.1
    assert lrs([1] * 7, patience=1, min_lr=0.005) == [1, 1, 0.1, 0.1, 0.1 * 0.1, 0.1 * 0.1, 0.005]

    # SGD on |w| with lr 1: every step has size 1, so w bounces between 0.3 and -0.7 and
    # the loss never gets better. dropping the lr each time it stalls lets w settle near 0
    def run(use_schedule):
        w = tensor([0.3])
        opt = SGD([w], lr=1.0)
        schedule = ReduceLROnPlateau(opt, factor=0.5, patience=2) if use_schedule else None
        for _ in range(60):
            loss = (w * w + 1e-12) ** 0.5
            opt.zero_grad()
            loss.backward()
            opt.step()
            if schedule:
                schedule.step(abs(w.data[0]))
        return abs(w.data[0])
    assert close(run(False), 0.3) and run(True) < 1e-4

    opt = SGD([tensor([0.0])], lr=1.0)
    for kwargs, word in [({"factor": 1.0}, "factor"), ({"factor": 0.0}, "factor"), ({"patience": -1}, "patience"),
                         ({"patience": 1.5}, "patience"), ({"patience": True}, "patience"),
                         ({"threshold": -0.1}, "threshold"), ({"min_lr": -1.0}, "min_lr")]:
        assert raises_with(lambda: ReduceLROnPlateau(opt, **kwargs), ValueError, word)


def test_batches():
    # row i of x is [i, 10i], label i, so every pair can be checked after shuffling
    x = tensor([[float(i), 10.0 * i] for i in range(10)])
    labels = list(range(10))

    in_order = list(batches(x, labels, batch_size=4, shuffle=False))
    assert [len(yb) for _, yb in in_order] == [4, 4, 2]
    assert in_order[0][0].shape == (4, 2) and in_order[2][0].shape == (2, 2)
    assert in_order[1][0].data == [4.0, 40.0, 5.0, 50.0, 6.0, 60.0, 7.0, 70.0]
    assert in_order[1][1] == [4, 5, 6, 7]

    random.seed(11)
    orders = []
    for _ in range(2):
        seen = []
        for xb, yb in batches(x, labels, batch_size=3):
            for r, label in enumerate(yb):
                assert xb.data[2 * r] == label and xb.data[2 * r + 1] == 10.0 * label
            seen += yb
        assert sorted(seen) == labels
        orders.append(seen)
    assert orders[0] != labels and orders[0] != orders[1]

    # y as a tensor, and 3-d rows keep their shape
    y = tensor([[float(i)] for i in range(10)])
    xb, yb = next(batches(x, y, batch_size=5, shuffle=False))
    assert yb.shape == (5, 1) and yb.data == [0.0, 1.0, 2.0, 3.0, 4.0]
    images = tensor([[[float(i)] * 2] * 2 for i in range(6)])
    xb, yb = next(batches(images, labels[:6], batch_size=4, shuffle=False))
    assert xb.shape == (4, 2, 2) and xb.data[4:8] == [1.0] * 4

    # batches are fresh tensors, outside the graph
    assert xb._prev == set()

    assert raises(lambda: next(batches(x, labels[:9], 4)), ValueError)
    assert raises(lambda: next(batches(x, labels, 0)), ValueError)
    assert raises(lambda: next(batches(x, labels, 2.0)), ValueError)


def test_bpe():
    # by hand: aa is the most common pair (4 times, counting overlaps), then aa+a and ab tie
    # at 2 and the one seen first wins, then aaa+b. after that no pair occurs twice
    tok = bpe("aaabdaaabac", 300)
    assert len(tok) == 259 and tok.merges == [(97, 97), (256, 97), (257, 98)]
    assert tok.vocab[256:] == [b"aa", b"aaa", b"aaab"]
    assert tok.encode("aaabdaaabac") == [258, 100, 258, 97, 99]
    # merges go in the order they were learned, not longest first: aaaaa becomes aa aa a,
    # and then aa+a joins the last two
    assert tok.encode("aaaaa") == [256, 257]
    assert bpe("aaabdaaabac", 257).merges == [(97, 97)] and len(bpe("abc", 400)) == 256

    # decode gives back the text, including characters the training text never had
    text = ("the cat sat on the mat. the dog sat on the log. " * 20) + "then they all sat."
    tok = bpe(text, 300)
    for t in [text, "", "x", "the mat", "théâtre, 日本語, emoji \U0001F600!"]:
        assert tok.decode(tok.encode(t)) == t
    assert tok.encode("") == [] and tok.encode("x") == [ord("x")]
    # and the text takes far fewer tokens than bytes
    assert len(tok.encode(text)) < len(text.encode()) / 4
    assert all(tok.vocab[256 + k] == tok.vocab[a] + tok.vocab[b] for k, (a, b) in enumerate(tok.merges))

    # encoding by earliest merge first is the same as applying every merge in order
    random.seed(31)
    for _ in range(20):
        sample_text = "".join(random.choice("the cat sat on mat dog log") for _ in range(60))
        ids = list(sample_text.encode())
        for k, pair in enumerate(tok.merges):
            merged, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    merged.append(256 + k)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        assert tok.encode(sample_text) == ids

    # ids that cut a character's bytes apart decode to the replacement character
    tok = bpe("abc", 256)
    assert tok.encode("日") == [230, 151, 165] and tok.decode([230, 151]) == "\ufffd"

    for bad in [255, 0, 300.0, True]:
        assert raises_with(lambda: bpe("abc", bad), ValueError, "vocab_size")
    for bad in [[256], [-1], [1.0], [True]]:
        assert raises_with(lambda: tok.decode(bad), ValueError, "not an id")


def test_save_and_load():
    random.seed(12)
    model = MLP([3, 4, 2])
    names = [name for name, _ in model.named_parameters()]
    assert names == ["layers.0.w", "layers.0.b", "layers.1.w", "layers.1.b"]
    assert [name for name, _ in sequential(linear(2, 2), model).named_parameters()][2:] == [
        "layers.1.layers.0.w", "layers.1.layers.0.b", "layers.1.layers.1.w", "layers.1.layers.1.b"]

    x = rand_tensor(5, 3)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "weights.json")
        model.save(path)
        with open(path) as f:
            state = json.load(f)
        assert list(state) == names and state["layers.0.w"]["shape"] == [3, 4]

        # a fresh model with other random weights gives the same numbers after loading
        other = MLP([3, 4, 2])
        assert other(x).data != model(x).data
        tensors_before = other.parameters()
        other.load(path)
        assert other(x).data == model(x).data
        assert all(a.data == b.data for a, b in zip(other.parameters(), model.parameters()))

        # loading copies into the same tensors, so an optimizer made earlier still updates them
        assert all(a is b for a, b in zip(other.parameters(), tensors_before))
        opt = SGD(tensors_before, lr=0.1)
        other(x).sum().backward()
        opt.step()
        assert other(x).data != model(x).data

        assert raises(lambda: MLP([3, 5, 2]).load(path), ValueError)
        assert raises(lambda: MLP([3, 4, 4, 2]).load(path), ValueError)
        assert raises(lambda: linear(3, 4).load(path), ValueError)

        # names come from where tensors are stored. sequential keeps its layers in
        # self.layers like MLP does, so the same two linears load, but a relu between
        # them moves the second one to layers.2
        stack = sequential(linear(3, 4), linear(4, 2))
        stack.load(path)
        assert [p.data for p in stack.parameters()] == [p.data for p in model.parameters()]
        assert raises(lambda: sequential(linear(3, 4), lambda h: h.relu(), linear(4, 2)).load(path), ValueError)


def test_layer_norm():
    random.seed(13)
    x = rand_tensor(3, 5) * 4.0 + 1.0
    out = x.layer_norm()
    for r in range(3):
        row = x.data[5 * r:5 * r + 5]
        mean = math.fsum(row) / 5
        var = math.fsum((v - mean) ** 2 for v in row) / 5
        for j in range(5):
            assert close(out.data[5 * r + j], (row[j] - mean) / math.sqrt(var + 1e-5))
        assert abs(math.fsum(out.data[5 * r:5 * r + 5])) < 1e-12

    # a constant row has nothing to normalize, and eps keeps it at 0 instead of 0 / 0
    assert tensor([[2.0, 2.0, 2.0]]).layer_norm().data == [0.0, 0.0, 0.0]

    # the sum of a normalized row is always 0, so weight the outputs to get real gradients
    r = rand_tensor(3, 5)
    gradcheck(lambda a: (a.layer_norm() * r).sum(), x)
    cube = tensor([[[random.uniform(-2, 2) for _ in range(4)] for _ in range(3)] for _ in range(2)])
    target = tensor([[[random.uniform(-1, 1) for _ in range(4)] for _ in range(3)] for _ in range(2)])
    gradcheck(lambda a: a.layer_norm(eps=0.1).mse_loss(target), cube)

    # the layer starts as a plain normalization, then gamma and beta get trained
    norm = layer_norm(5)
    assert [name for name, _ in norm.named_parameters()] == ["gamma", "beta"]
    assert norm(x).data == out.data
    norm.gamma.data = [random.uniform(0.5, 2) for _ in range(5)]
    norm.beta.data = [random.uniform(-1, 1) for _ in range(5)]
    y = rand_tensor(3, 5)
    gradcheck(lambda a, gamma, beta: norm(a).mse_loss(y), x, norm.gamma, norm.beta)

    model = sequential(linear(5, 8), layer_norm(8), lambda h: h.relu(), linear(8, 5))
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())

    assert raises(lambda: norm(rand_tensor(3, 4)), ValueError)


def test_rms_norm():
    random.seed(37)
    x = rand_tensor(3, 5) * 4.0 + 1.0
    out = x.rms_norm()
    for r in range(3):
        row = x.data[5 * r:5 * r + 5]
        ms = math.fsum(v * v for v in row) / 5
        for j in range(5):
            assert close(out.data[5 * r + j], row[j] / math.sqrt(ms + 1e-5))
        # the squares average to ms / (ms + eps), just under 1
        assert close(math.fsum(v * v for v in out.data[5 * r:5 * r + 5]) / 5, ms / (ms + 1e-5))

    # unlike layer_norm it doesn't subtract the mean: a constant row stays (almost) 1s
    # instead of becoming 0s, and an all-zero row stays 0 thanks to eps
    assert all(close(v, 2.0 / math.sqrt(4.0 + 1e-5)) for v in tensor([[2.0, 2.0, 2.0]]).rms_norm().data)
    assert tensor([[0.0, 0.0, 0.0]]).rms_norm().data == [0.0, 0.0, 0.0]
    # scaling a row by c only changes the output through eps: it's the same as using eps / c^2
    big, small_eps = (x * 1000.0).rms_norm(), x.rms_norm(eps=1e-5 / 1000.0 ** 2)
    assert all(close(a, b) for a, b in zip(big.data, small_eps.data))
    assert all(abs(a - b) < 1e-5 for a, b in zip(big.data, out.data))

    # weight the outputs so the grads aren't hidden by symmetry
    w = rand_tensor(3, 5)
    gradcheck(lambda a: (a.rms_norm() * w).sum(), x)
    cube = tensor([[[random.uniform(-2, 2) for _ in range(4)] for _ in range(3)] for _ in range(2)])
    target = tensor([[[random.uniform(-1, 1) for _ in range(4)] for _ in range(3)] for _ in range(2)])
    gradcheck(lambda a: a.rms_norm(eps=0.1).mse_loss(target), cube)
    gradcheck(lambda a: (a.rms_norm() * a).sum(), x)

    # since scaling a row doesn't change the output, the grad of each row points across
    # the row, not along it: sum(x * dL/dx) is about 0 for every row
    x.grad = [0.0] * 15
    (x.rms_norm() * w).sum().backward()
    for r in range(3):
        assert abs(math.fsum(a * b for a, b in zip(x.data[5 * r:5 * r + 5], x.grad[5 * r:5 * r + 5]))) < 1e-5

    # the layer starts as a plain normalization, then gamma gets trained
    norm = rms_norm(5)
    assert [name for name, _ in norm.named_parameters()] == ["gamma"]
    assert norm(x).data == out.data
    norm.gamma.data = [random.uniform(0.5, 2) for _ in range(5)]
    y = rand_tensor(3, 5)
    for r in range(3):
        row = x.data[5 * r:5 * r + 5]
        rms = math.sqrt(math.fsum(v * v for v in row) / 5 + 1e-5)
        for j in range(5):
            assert close(norm(x).data[5 * r + j], row[j] / rms * norm.gamma.data[j])
    gradcheck(lambda a, gamma: norm(a).mse_loss(y), x, norm.gamma)

    model = sequential(linear(5, 8), rms_norm(8), lambda h: h.silu(), linear(8, 5))
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())

    assert raises(lambda: norm(rand_tensor(3, 4)), ValueError)
    assert repr(norm) == "RMSNorm(5, eps=1e-05)"
    loose = rms_norm(3, eps=0.5)
    assert all(close(v, 2.0 / math.sqrt(4.0 + 0.5)) for v in loose(tensor([[2.0, 2.0, 2.0]])).data)


def test_group_norm():
    def ref(x, N, C, P, G, gamma, beta, eps=1e-5):
        # x flat (N, C, P): each example's group of C // G channels, all P positions,
        # to mean 0 and variance 1, then each channel's gamma and beta
        out = [0.0] * len(x)
        size = C // G * P
        for n in range(N):
            for g in range(G):
                start = (n * C + g * (C // G)) * P
                vals = x[start:start + size]
                m = sum(vals) / size
                v = sum((a - m) ** 2 for a in vals) / size
                for k in range(size):
                    c = g * (C // G) + k // P
                    out[start + k] = (vals[k] - m) / math.sqrt(v + eps) * gamma[c] + beta[c]
        return out

    random.seed(6)
    N, C, H, W = 3, 6, 2, 3
    data = [random.uniform(-2, 2) for _ in range(N * C * H * W)]
    for G in (1, 2, 3, 6):
        layer = group_norm(G, C)
        layer.gamma.data = [random.uniform(0.5, 1.5) for _ in range(C)]
        layer.beta.data = [random.uniform(-1, 1) for _ in range(C)]
        out = layer(tensor(data).reshape(N, C, H, W))
        assert out.shape == (N, C, H, W)
        want = ref(data, N, C, H * W, G, layer.gamma.data, layer.beta.data)
        assert all(close(a, b, rel=1e-9, abs_tol=1e-12) for a, b in zip(out.data, want)), G

    # (N, C) with no positions, and (N, C, L)
    flat = [random.uniform(-1, 1) for _ in range(4 * 6)]
    assert all(close(a, b) for a, b in zip(group_norm(3, 6)(tensor(flat).reshape(4, 6)).data, ref(flat, 4, 6, 1, 3, [1.0] * 6, [0.0] * 6)))
    seq = [random.uniform(-1, 1) for _ in range(2 * 4 * 5)]
    assert all(close(a, b) for a, b in zip(group_norm(2, 4)(tensor(seq).reshape(2, 4, 5)).data, ref(seq, 2, 4, 5, 2, [1.0] * 4, [0.0] * 4)))

    # one group is layer_norm over everything in an example
    x = tensor(data).reshape(N, C, H, W)
    one = group_norm(1, C)(x)
    whole = tensor(data).reshape(N, C * H * W).layer_norm()
    assert all(close(a, b) for a, b in zip(one.data, whole.data))
    # an example's output doesn't depend on the rest of the batch
    alone = group_norm(2, C)(tensor(data[:C * H * W]).reshape(1, C, H, W))
    assert all(close(a, b) for a, b in zip(alone.data, group_norm(2, C)(x).data[:C * H * W]))

    # grads, to the input and to gamma and beta
    layer = group_norm(3, C)
    layer.gamma.data = [random.uniform(0.5, 1.5) for _ in range(C)]
    small = tensor([random.uniform(-2, 2) for _ in range(2 * C * 2)]).reshape(2, C, 2)
    weights = tensor([random.uniform(-1, 1) for _ in range(2 * C * 2)]).reshape(2, C, 2)
    gradcheck(lambda x, g, b: (layer(x) * weights).sum(), small, layer.gamma, layer.beta)
    assert len(layer.parameters()) == 2
    assert repr(layer) == "GroupNorm(3, 6, eps=1e-05)"

    for bad in ((4, 6), (0, 6), (2, 0), (2.0, 6), (True, 6)):
        assert raises(lambda: group_norm(*bad), ValueError), bad
    assert raises(lambda: group_norm(2, 6)(tensor(data).reshape(N, C * H * W)), ValueError)
    assert raises(lambda: group_norm(2, 6)(tensor([1.0] * 6)), ValueError)


def test_batch_norm():
    random.seed(14)
    x = rand_tensor(6, 3) * 3.0 + 2.0
    norm = batch_norm(3)
    out = norm(x)

    # training mode: each column is normalized with its own batch mean and variance
    for j in range(3):
        col = x.data[j::3]
        mean = math.fsum(col) / 6
        var = math.fsum((v - mean) ** 2 for v in col) / 6
        for i in range(6):
            assert close(out.data[3 * i + j], (col[i] - mean) / math.sqrt(var + 1e-5))
        # running stats start at 0 and 1 and move 10% of the way to the batch values,
        # using the unbiased variance (divide by 5 instead of 6)
        assert close(norm.running_mean.data[j], 0.1 * mean)
        assert close(norm.running_var.data[j], 0.9 + 0.1 * var * 6 / 5)

    # after many steps on the same batch the running stats reach the batch values
    for _ in range(300):
        norm(x)
    for j in range(3):
        col = x.data[j::3]
        mean = math.fsum(col) / 6
        assert close(norm.running_mean.data[j], mean, rel=1e-9, abs_tol=1e-12)
        assert close(norm.running_var.data[j], math.fsum((v - mean) ** 2 for v in col) / 5)

    # eval mode uses the running stats, works on one row and leaves the stats alone
    norm.gamma.data = [2.0, 0.5, 1.0]
    norm.beta.data = [0.1, -0.2, 0.3]
    norm.eval()
    stats = norm.running_mean.data[:], norm.running_var.data[:]
    one = tensor([[1.0, -1.0, 0.5]])
    out = norm(one)
    for j in range(3):
        expected = (one.data[j] - stats[0][j]) / math.sqrt(stats[1][j] + 1e-5)
        assert close(out.data[j], expected * norm.gamma.data[j] + norm.beta.data[j])
    assert (norm.running_mean.data, norm.running_var.data) == stats

    # gradients, in both modes. in training, every input also moves the batch mean and var
    y = rand_tensor(6, 3)
    gradcheck(lambda a, gamma, beta: norm(a).mse_loss(y), x, norm.gamma, norm.beta)
    norm.train()
    gradcheck(lambda a, gamma, beta: norm(a).mse_loss(y), x, norm.gamma, norm.beta)
    model = sequential(linear(3, 4), batch_norm(4), lambda h: h.relu(), linear(4, 3))
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())

    # running stats are buffers: saved and loaded, but never given to the optimizer
    assert norm.parameters() == [norm.gamma, norm.beta]
    assert [name for name, _ in model.named_buffers()] == ["layers.1.running_mean", "layers.1.running_var"]
    stats = norm.running_mean.data[:], norm.running_var.data[:]
    opt = AdamW(norm.parameters(), lr=0.1, weight_decay=0.5)
    opt.step()
    assert (norm.running_mean.data, norm.running_var.data) == stats

    model.eval()
    copy = sequential(linear(3, 4), batch_norm(4), lambda h: h.relu(), linear(4, 3))
    copy.eval()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "weights.json")
        model.save(path)
        copy.load(path)
    assert copy.layers[1].running_var.data == model.layers[1].running_var.data
    assert copy(x).data == model(x).data

    assert raises(lambda: norm(tensor([[1.0, 2.0, 3.0]])), ValueError)
    assert raises(lambda: norm(rand_tensor(4, 2)), ValueError)
    assert raises(lambda: batch_norm(3, momentum=1.5), ValueError)


def test_embedding():
    random.seed(15)
    emb = embedding(5, 3)
    assert emb.weight.shape == (5, 3)
    assert [name for name, _ in emb.named_parameters()] == ["weight"]
    row = lambda i: emb.weight.data[3 * i:3 * i + 3]

    out = emb([[4, 0, 4], [2, 2, 1]])
    assert out.shape == (2, 3, 3)
    for n, i in enumerate([4, 0, 4, 2, 2, 1]):
        assert out.data[3 * n:3 * n + 3] == row(i)
    assert emb(3).shape == (3,) and emb(3).data == row(3)
    assert emb(tensor([1.0, 0.0])).data == row(1) + row(0)

    # a repeated id gets the grads of every place it was used; unused ids get none
    emb([1, 1, 2]).sum().backward()
    assert emb.weight.grad == [0.0] * 3 + [2.0] * 3 + [1.0] * 3 + [0.0] * 6

    ids = [[0, 3], [3, 3]]
    r = tensor([[[random.uniform(-1, 1) for _ in range(3)] for _ in range(2)] for _ in range(2)])
    gradcheck(lambda w: (emb(ids) * r).sum(), emb.weight)

    # same values and grads as multiplying one-hot rows by the table
    flat = [0, 3, 3, 3]
    one_hot = tensor([[1.0 if c == i else 0.0 for c in range(5)] for i in flat])
    y = rand_tensor(4, 3)
    emb.zero_grad()
    emb(flat).mse_loss(y).backward()
    lookup_grad = emb.weight.grad[:]
    emb.zero_grad()
    product = one_hot @ emb.weight
    assert product.data == emb(flat).data
    product.mse_loss(y).backward()
    assert all(close(a, b) for a, b in zip(lookup_grad, emb.weight.grad))

    # init is standard normal
    random.seed(16)
    big = embedding(200, 50).weight.data
    mean = sum(big) / len(big)
    assert abs(mean) < 0.03 and abs(sum((v - mean) ** 2 for v in big) / len(big) - 1.0) < 0.05

    # learns: embed each of 4 ids in 2 dims, then a linear layer reads the id back out
    random.seed(17)
    model = sequential(embedding(4, 2), linear(2, 4))
    opt = Adam(model.parameters(), lr=0.1)
    for _ in range(100):
        loss = model([0, 1, 2, 3]).log_softmax().nll_loss([0, 1, 2, 3])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert model([0, 1, 2, 3]).accuracy([0, 1, 2, 3]) == 1.0

    for bad in [-1, 5, 1.5, True]:
        assert raises(lambda: emb([0, bad]), ValueError)


def test_sinusoidal_positions():
    # against math.sin and math.cos, including positions far past 2 pi
    for length, dim, base in [(20, 8, 10000.0), (2000, 4, 10000.0), (5, 6, 100.0)]:
        pe = sinusoidal_positions(length, dim, base)
        assert pe.shape == (length, dim)
        for p in range(length):
            for i in range(dim // 2):
                w = 1 / base ** (2 * i / dim)
                assert close(pe.get_element(p, 2 * i), math.sin(p * w), abs_tol=1e-12)
                assert close(pe.get_element(p, 2 * i + 1), math.cos(p * w), abs_tol=1e-12)
    pe = sinusoidal_positions(2, 4)
    assert all(close(a, b, abs_tol=1e-15) for a, b in zip(pe.data, [0.0, 1.0, 0.0, 1.0,
                                                                 math.sin(1), math.cos(1), math.sin(0.01), math.cos(0.01)]))

    # moving k positions on turns each pair by the same angle k * w, wherever it starts
    pe = sinusoidal_positions(30, 8)
    k = 7
    for i in range(4):
        w = 1 / 10000 ** (2 * i / 8)
        for p in range(30 - k):
            sin_p, cos_p = pe.get_element(p, 2 * i), pe.get_element(p, 2 * i + 1)
            assert close(pe.get_element(p + k, 2 * i), sin_p * math.cos(k * w) + cos_p * math.sin(k * w), abs_tol=1e-12)
            assert close(pe.get_element(p + k, 2 * i + 1), cos_p * math.cos(k * w) - sin_p * math.sin(k * w), abs_tol=1e-12)
    # so how alike two rows are depends only on how far apart they are, and near rows are more alike
    def dot(a, b):
        return math.fsum(x * y for x, y in zip(pe[a].data, pe[b].data))
    assert close(dot(3, 5), dot(20, 22), abs_tol=1e-12) and close(dot(10, 10), 4.0)
    assert dot(10, 10) > dot(10, 11) > dot(10, 13)

    # added to token vectors it gives the same token a different vector at each position
    random.seed(24)
    tok = embedding(10, 8)
    x = tok(tensor([[3, 3, 3], [1, 2, 3]])) + sinusoidal_positions(3, 8)
    assert x.shape == (2, 3, 8) and x[0, 0].data != x[0, 1].data
    assert all(close(a, b) for a, b in zip(x[1, 2].data, x[0, 2].data))

    assert raises_with(lambda: sinusoidal_positions(0, 4), ValueError, "length")
    assert raises_with(lambda: sinusoidal_positions(True, 4), ValueError, "length")
    assert raises_with(lambda: sinusoidal_positions(3.0, 4), ValueError, "length")
    assert raises_with(lambda: sinusoidal_positions(3, 0), ValueError, "dim")
    assert raises_with(lambda: sinusoidal_positions(3, 5), ValueError, "even")
    assert raises_with(lambda: sinusoidal_positions(3, 4, base=1.0), ValueError, "base")


def test_rotary_embedding():
    def ref(x, base):
        # straight from the formula, with math.cos and math.sin
        T, d = x.shape[-2:]
        out = []
        for r in range(len(x.data) // d):
            row, p = x.data[r * d:(r + 1) * d], r % T
            for i in range(d // 2):
                a = p / base ** (2 * i / d)
                out += [row[2 * i] * math.cos(a) - row[2 * i + 1] * math.sin(a),
                        row[2 * i] * math.sin(a) + row[2 * i + 1] * math.cos(a)]
        return out

    random.seed(28)
    for shape, base in [((5, 4), 10000.0), ((2, 6, 8), 10000.0), ((2, 3, 5, 6), 100.0), ((1, 30, 2), 10.0)]:
        x = rand_shape(*shape)
        out = rotary_embedding(x, base)
        assert out.shape == x.shape
        assert all(close(a, b, abs_tol=1e-12) for a, b in zip(out.data, ref(x, base)))
        r = rand_shape(*shape)
        gradcheck(lambda t: (rotary_embedding(t, base) * r).sum(), x)

    # position 0 isn't turned, and every pair keeps its length
    x = rand_shape(2, 7, 6)
    out = rotary_embedding(x)
    for b in range(2):
        assert all(close(u, v, abs_tol=1e-15) for u, v in zip(out[b, 0].data, x[b, 0].data))
    def pair_lengths(t):
        return [t.data[k] ** 2 + t.data[k + 1] ** 2 for k in range(0, len(t.data), 2)]
    assert all(close(u, v) for u, v in zip(pair_lengths(out), pair_lengths(x)))

    # the same query and the same key at every position: once both are turned, the score
    # between positions m and n only depends on m - n, and it does change with m - n
    T = 6
    q = rotary_embedding(tensor([rand_shape(8).data] * T))
    k = rotary_embedding(tensor([rand_shape(8).data] * T))
    scores = q @ k.transpose()
    for m in range(T - 1):
        for n in range(T - 1):
            assert close(scores.get_element(m + 1, n + 1), scores.get_element(m, n), abs_tol=1e-12)
    assert not close(scores.get_element(0, 0), scores.get_element(3, 0))

    # in attention, on (B, heads, T, head_dim) queries and keys
    q, k, v = rand_shape(2, 2, 4, 6), rand_shape(2, 2, 4, 6), rand_shape(2, 2, 4, 6)
    r = rand_shape(2, 2, 4, 6)
    gradcheck(lambda a, b, c: (scaled_dot_product_attention(rotary_embedding(a), rotary_embedding(b), c, causal=True) * r).sum(), q, k, v)

    # start: rows start.. of a longer run give the same as turning them on their own from start
    x = rand_shape(2, 9, 6)
    full = rotary_embedding(x)
    for start, T in [(0, 9), (4, 5), (8, 1), (3, 2)]:
        part = rotary_embedding(x[:, start:start + T], start=start)
        assert part.data == full[:, start:start + T].data
    assert rotary_embedding(x, start=1000).data != full.data
    r = rand_shape(2, 9, 6)
    gradcheck(lambda t: (rotary_embedding(t, start=7) * r).sum(), x)
    for bad in [-1, 2.0, True]:
        assert raises_with(lambda: rotary_embedding(x, start=bad), ValueError, "start")

    assert raises_with(lambda: rotary_embedding(rand_shape(4)), ValueError, "(..., T, d)")
    assert raises_with(lambda: rotary_embedding(rand_shape(3, 5)), ValueError, "rotary_embedding needs an even")
    assert raises_with(lambda: rotary_embedding(rand_shape(3, 4), base=1.0), ValueError, "base")


def test_xavier_and_kaiming_init():
    random.seed(18)

    def variance(t):
        mean = math.fsum(t.data) / len(t.data)
        return math.fsum((v - mean) ** 2 for v in t.data) / len(t.data)

    # (fan_in, fan_out) = (300, 100), 30000 samples, so the variance lands within a few percent
    shape = (300, 100)
    blank = lambda: tensor([0.0] * 30000, shape=shape)
    cases = [
        (xavier_uniform(blank()), 2 / 400, (6 / 400) ** 0.5),
        (xavier_uniform(blank(), gain=2.0), 4 * 2 / 400, 2 * (6 / 400) ** 0.5),
        (xavier_normal(blank()), 2 / 400, None),
        (kaiming_uniform(blank()), 2 / 300, (6 / 300) ** 0.5),
        (kaiming_uniform(blank(), negative_slope=0.5), 2 / (1.25 * 300), (6 / (1.25 * 300)) ** 0.5),
        (kaiming_normal(blank()), 2 / 300, None),
    ]
    for w, expected_var, bound in cases:
        assert abs(variance(w) / expected_var - 1) < 0.05
        assert abs(math.fsum(w.data) / len(w.data)) < 0.1 * expected_var ** 0.5
        if bound is not None:
            assert max(abs(v) for v in w.data) <= bound
            assert max(abs(v) for v in w.data) > 0.99 * bound

    # fills in place, so a layer's weight can be re-initialized directly
    layer = linear(4, 3)
    assert kaiming_normal(layer.w) is layer.w and layer.parameters()[0] is layer.w

    # through 10 relu layers the signal keeps roughly its size with kaiming, but shrinks
    # about 6x per layer with linear's default (var(w) = 1 / (3 fan_in), then relu halves it).
    # narrow random layers make the kaiming size wander: 0.06 to 8.5 over seeds 0-99,
    # against at most 2e-7 with the default
    random.seed(19)
    x = tensor([[random.gauss(0.0, 1.0) for _ in range(32)] for _ in range(16)])
    sizes = []
    for init in [None, kaiming_normal]:
        h = x
        for _ in range(10):
            layer = linear(32, 32)
            if init:
                init(layer.w)
            h = layer(h).relu()
        sizes.append(math.fsum(v * v for v in h.data) / len(h.data))
    assert 0.01 < sizes[1] < 100
    assert sizes[0] < 1e-5

    for init in [xavier_uniform, xavier_normal, kaiming_uniform, kaiming_normal]:
        assert raises(lambda: init(tensor([1.0, 2.0])), ValueError)


def rand_shape(*shape, low=-1.0, high=1.0):
    size = 1
    for d in shape:
        size *= d
    return tensor([random.uniform(low, high) for _ in range(size)], shape=shape)


def ref_conv2d(x, w, stride, padding):
    # straight from the definition, reading 0 outside the image
    N, C, H, W = x.shape
    O, _, KH, KW = w.shape
    def pixel(n, c, y, z):
        return x.get_element(n, c, y, z) if 0 <= y < H and 0 <= z < W else 0.0
    OH = (H + 2 * padding - KH) // stride + 1
    OW = (W + 2 * padding - KW) // stride + 1
    return [math.fsum(pixel(n, c, i * stride + a - padding, j * stride + b - padding) * w.get_element(o, c, a, b)
                      for c in range(C) for a in range(KH) for b in range(KW))
            for n in range(N) for o in range(O) for i in range(OH) for j in range(OW)]


def test_conv2d():
    # a 2x2 filter of ones adds up each 2x2 patch
    x = tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]])
    ones = tensor([[[[1.0, 1.0], [1.0, 1.0]]]])
    assert x.conv2d(ones).data == [12.0, 16.0, 24.0, 28.0]
    # with a zero border the corners only see one pixel; stride 2 skips every other stop
    padded = x.conv2d(ones, padding=1)
    assert padded.shape == (1, 1, 4, 4) and padded.data[0] == 1.0 and padded.data[15] == 9.0
    assert x.conv2d(ones, stride=2, padding=1).data == [1.0, 5.0, 11.0, 28.0]

    random.seed(20)
    for N, C, H, W, O, K, stride, padding in [(2, 2, 5, 4, 3, 3, 1, 1), (1, 3, 6, 6, 2, 2, 2, 0),
                                              (2, 1, 5, 7, 2, 3, 2, 2), (1, 2, 4, 4, 1, 4, 1, 0)]:
        x, w = rand_shape(N, C, H, W), rand_shape(O, C, K, K)
        out = x.conv2d(w, stride, padding)
        OH, OW = (H + 2 * padding - K) // stride + 1, (W + 2 * padding - K) // stride + 1
        assert out.shape == (N, O, OH, OW)
        assert all(close(a, b) for a, b in zip(out.data, ref_conv2d(x, w, stride, padding)))

    # a filter as big as the image is one dot product per filter: a matmul on the flat image
    x, w = rand_shape(3, 2, 4, 4), rand_shape(5, 2, 4, 4)
    as_matmul = x.reshape(3, 32) @ w.reshape(5, 32).transpose()
    assert all(close(a, b) for a, b in zip(x.conv2d(w).data, as_matmul.data))
    # a 1x1 filter mixes the channels at each pixel, like a linear layer on every pixel
    w = rand_shape(4, 2, 1, 1)
    # (N, C, H, W) -> (N, W, H, C), one pixel per row, matmul, then back to (N, O, H, W)
    pixels = x.transpose(1, 3).reshape(48, 2)
    per_pixel = (pixels @ w.reshape(4, 2).transpose()).reshape(3, 4, 4, 4).transpose(1, 3)
    assert all(close(a, b) for a, b in zip(x.conv2d(w).data, per_pixel.data))

    x, w = rand_shape(2, 2, 4, 5), rand_shape(3, 2, 3, 3)
    for stride, padding in [(1, 0), (1, 1), (2, 1)]:
        r = rand_shape(*x.conv2d(w, stride, padding).shape)
        gradcheck(lambda a, f: (a.conv2d(f, stride, padding) * r).sum(), x, w)

    # the layer: one bias per filter, added to every pixel of that filter's output
    layer = conv2d(2, 3, kernel_size=3, padding=1)
    assert [name for name, _ in layer.named_parameters()] == ["w", "b"]
    assert layer.w.shape == (3, 2, 3, 3) and max(abs(v) for v in layer.w.data) <= 18 ** -0.5
    layer.b.data = [1.0, -2.0, 0.5]
    out, plain = layer(x), x.conv2d(layer.w, padding=1)
    for k in range(len(out.data)):
        assert close(out.data[k], plain.data[k] + layer.b.data[(k // 20) % 3])

    model = sequential(conv2d(2, 3, 3, padding=1), lambda h: h.relu(), conv2d(3, 2, 2, stride=2))
    y = rand_shape(2, 2, 2, 2)
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())

    # init works on conv weights, with fan-in C * K * K = 144 and fan-out O * K * K = 900
    w = tensor([0.0] * 14400, shape=(100, 16, 3, 3))
    for init, expected in [(kaiming_normal, 2 / 144), (xavier_uniform, 2 / (144 + 900))]:
        init(w)
        mean = math.fsum(w.data) / len(w.data)
        assert abs(math.fsum((v - mean) ** 2 for v in w.data) / len(w.data) / expected - 1) < 0.05

    image, filters = rand_shape(1, 2, 3, 3), rand_shape(1, 2, 2, 2)
    assert raises(lambda: image.conv2d(rand_shape(1, 3, 2, 2)), ValueError)
    assert raises(lambda: image.conv2d(rand_shape(1, 2, 4, 4)), ValueError)
    assert raises(lambda: image.conv2d(filters, stride=0), ValueError)
    assert raises(lambda: image.conv2d(filters, padding=-1), ValueError)
    assert raises(lambda: rand_shape(2, 3, 3).conv2d(filters), ValueError)


def test_max_pool2d_and_flatten():
    x = tensor([[[[1.0, 3.0, 2.0, 0.0],
                  [4.0, 2.0, 1.0, 5.0],
                  [0.0, 1.0, 9.0, 8.0],
                  [7.0, 6.0, 3.0, 2.0]]]])
    out = x.max_pool2d(2)
    assert out.shape == (1, 1, 2, 2) and out.data == [4.0, 5.0, 7.0, 9.0]

    # each grad goes to the winner of its window only
    (out * tensor([[[[1.0, 2.0], [3.0, 4.0]]]])).sum().backward()
    assert x.grad == [0.0, 0.0, 0.0, 0.0,
                      1.0, 0.0, 0.0, 2.0,
                      0.0, 0.0, 4.0, 0.0,
                      3.0, 0.0, 0.0, 0.0]

    # overlapping windows (stride 1): the 9 wins all four windows and gets all four grads
    x = tensor([[[[1.0, 2.0, 0.0], [3.0, 9.0, 4.0], [0.0, 5.0, 1.0]]]])
    out = x.max_pool2d(2, stride=1)
    assert out.data == [9.0] * 4
    out.sum().backward()
    assert x.grad[4] == 4.0 and sum(x.grad) == 4.0

    # on a tie the first value wins
    x = tensor([[[[2.0, 2.0], [2.0, 2.0]]]])
    x.max_pool2d(2).sum().backward()
    assert x.grad == [1.0, 0.0, 0.0, 0.0]

    random.seed(21)
    for N, C, H, W, K, stride in [(2, 3, 5, 6, 2, None), (1, 2, 7, 7, 3, 2), (2, 1, 4, 5, 2, 1)]:
        x = rand_shape(N, C, H, W)
        S = stride or K
        out = x.max_pool2d(K, stride)
        OH, OW = (H - K) // S + 1, (W - K) // S + 1
        assert out.shape == (N, C, OH, OW)
        expected = [max(x.get_element(n, c, i * S + a, j * S + b) for a in range(K) for b in range(K))
                    for n in range(N) for c in range(C) for i in range(OH) for j in range(OW)]
        assert out.data == expected
        r = rand_shape(N, C, OH, OW)
        gradcheck(lambda a: (a.max_pool2d(K, stride) * r).sum(), x)

    # flatten is a reshape that keeps the order of the values
    x = rand_shape(2, 3, 4, 5)
    assert x.flatten().shape == (120,) and x.flatten().data == x.data
    assert x.flatten(1).shape == (2, 60) and x.flatten(2).shape == (2, 3, 20)
    assert x.flatten(-1).shape == (2, 3, 4, 5) and tensor(3.0).flatten().shape == (1,)
    r = rand_shape(2, 60)
    gradcheck(lambda a: (a.flatten(1) * r).sum(), x)

    # conv, pool, flatten, linear: images in, one row of scores per image out
    model = sequential(conv2d(3, 4, 3, padding=1), lambda h: h.relu(), max_pool2d(2),
                       flatten(), linear(4 * 2 * 2, 3))
    assert max_pool2d(2).parameters() == [] and flatten().parameters() == []
    x = rand_shape(2, 3, 4, 5)
    assert model(x).shape == (2, 3)
    y = rand_shape(2, 3)
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())

    assert raises(lambda: rand_shape(3, 4, 4).max_pool2d(2), ValueError)
    assert raises(lambda: rand_shape(1, 1, 2, 2).max_pool2d(3), ValueError)
    assert raises(lambda: rand_shape(1, 1, 4, 4).max_pool2d(2, stride=0), ValueError)
    assert raises(lambda: x.flatten(4), IndexError)


def test_avg_pool2d():
    x = tensor([[[[1.0, 3.0, 2.0, 0.0],
                  [4.0, 2.0, 1.0, 5.0],
                  [0.0, 1.0, 9.0, 8.0],
                  [7.0, 6.0, 3.0, 2.0]]]])
    out = x.avg_pool2d(2)
    assert out.shape == (1, 1, 2, 2) and out.data == [2.5, 2.0, 3.5, 5.5]

    # every value in a window gets a quarter of that window's grad
    (out * tensor([[[[1.0, 2.0], [3.0, 4.0]]]])).sum().backward()
    assert x.grad == [0.25, 0.25, 0.5, 0.5,
                      0.25, 0.25, 0.5, 0.5,
                      0.75, 0.75, 1.0, 1.0,
                      0.75, 0.75, 1.0, 1.0]

    # overlapping windows (stride 1): the middle value is in all four windows, a corner in one
    x = tensor([[[[1.0, 2.0, 0.0], [3.0, 9.0, 4.0], [0.0, 5.0, 1.0]]]])
    out = x.avg_pool2d(2, stride=1)
    assert out.data == [3.75, 3.75, 4.25, 4.75]
    out.sum().backward()
    assert x.grad == [0.25, 0.5, 0.25, 0.5, 1.0, 0.5, 0.25, 0.5, 0.25]

    random.seed(23)
    for N, C, H, W, K, stride in [(2, 3, 5, 6, 2, None), (1, 2, 7, 7, 3, 2), (2, 1, 4, 5, 2, 1), (1, 1, 3, 4, 1, None)]:
        x = rand_shape(N, C, H, W)
        S = stride or K
        out = x.avg_pool2d(K, stride)
        OH, OW = (H - K) // S + 1, (W - K) // S + 1
        assert out.shape == (N, C, OH, OW)
        expected = [math.fsum(x.get_element(n, c, i * S + a, j * S + b) for a in range(K) for b in range(K)) / K ** 2
                    for n in range(N) for c in range(C) for i in range(OH) for j in range(OW)]
        assert all(close(a, b) for a, b in zip(out.data, expected))
        r = rand_shape(N, C, OH, OW)
        gradcheck(lambda a: (a.avg_pool2d(K, stride) * r).sum(), x)

    # on one channel it's a conv with a filter of 1 / K^2 everywhere
    x = rand_shape(2, 1, 6, 5)
    mean_filter = tensor([1 / 9] * 9, shape=(1, 1, 3, 3))
    for stride in [1, 2, 3]:
        assert all(close(a, b) for a, b in zip(x.avg_pool2d(3, stride).data, x.conv2d(mean_filter, stride).data))
    # a window as big as the image is the mean of each channel (global average pooling)
    x = rand_shape(2, 3, 4, 4)
    assert all(close(a, b) for a, b in zip(x.avg_pool2d(4).data, x.mean(axis=3).mean(axis=2).data))

    # the layer wraps the op and has no parameters
    pool = avg_pool2d(2)
    assert pool.parameters() == [] and pool(x).data == x.avg_pool2d(2).data
    assert avg_pool2d(3, 1)(x).data == x.avg_pool2d(3, 1).data
    assert repr(pool) == "AvgPool2d(kernel_size=2, stride=2)" and repr(avg_pool2d(3, 1)) == "AvgPool2d(kernel_size=3, stride=1)"
    model = sequential(conv2d(3, 4, 3, padding=1), lambda h: h.relu(), avg_pool2d(2), flatten(), linear(4 * 2 * 2, 3))
    y = rand_shape(2, 3)
    gradcheck(lambda *params: model(x).mse_loss(y), *model.parameters())

    assert raises_with(lambda: rand_shape(3, 4, 4).avg_pool2d(2), ValueError, "(N, C, H, W)")
    assert raises_with(lambda: rand_shape(1, 1, 2, 2).avg_pool2d(3), ValueError, "doesn't fit")
    assert raises_with(lambda: rand_shape(1, 1, 4, 4).avg_pool2d(2, stride=0), ValueError, "stride")
    assert raises_with(lambda: rand_shape(1, 1, 4, 4).avg_pool2d(0), ValueError, "kernel_size")
    assert raises_with(lambda: rand_shape(1, 1, 4, 4).avg_pool2d(True), ValueError, "kernel_size")
    assert raises_with(lambda: rand_shape(1, 1, 4, 4).avg_pool2d(2.0), ValueError, "kernel_size")


def test_rnn_cell():
    random.seed(22)
    cell = rnn_cell(3, 4)
    assert [name for name, _ in cell.named_parameters()] == ["w_x", "w_h", "b"]
    cell.b.data = [random.uniform(-1, 1) for _ in range(4)]

    x, h = rand_tensor(2, 3), rand_tensor(2, 4)
    out = cell(x, h)
    assert out.shape == (2, 4)
    for n in range(2):
        for j in range(4):
            pre = (math.fsum(x.get_element(n, i) * cell.w_x.get_element(i, j) for i in range(3))
                   + math.fsum(h.get_element(n, k) * cell.w_h.get_element(k, j) for k in range(4))
                   + cell.b.data[j])
            assert close(out.get_element(n, j), math.tanh(pre))
    assert cell(x).data == cell(x, tensor([0.0] * 8, shape=(2, 4))).data

    # backprop through time: grads for the shared weights and for every input, 4 steps back
    def run(*sequence):
        h = None
        for x_t in sequence:
            h = cell(x_t, h)
        return h

    sequence = [rand_tensor(2, 3) for _ in range(4)]
    y = rand_tensor(2, 4)
    gradcheck(lambda *params: run(*sequence).mse_loss(y), *cell.parameters())
    gradcheck(lambda *inputs: run(*inputs).mse_loss(y), *sequence)
    assert any(g != 0.0 for g in sequence[0].grad)

    # needs memory: read 6 random +-1 values and say at the end what the first one was.
    # the first value only reaches the output through the hidden state, step after step
    def make(n):
        rows = [[random.choice([-1.0, 1.0]) for _ in range(6)] for _ in range(n)]
        return [tensor([[r[t]] for r in rows]) for t in range(6)], [int(r[0] > 0) for r in rows]

    random.seed(23)
    cell, head = rnn_cell(1, 8), linear(8, 2)
    opt = Adam(cell.parameters() + head.parameters(), lr=0.05)
    for _ in range(100):
        inputs, labels = make(32)
        h = None
        for x_t in inputs:
            h = cell(x_t, h)
        loss = head(h).log_softmax().nll_loss(labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    inputs, labels = make(200)
    h = None
    for x_t in inputs:
        h = cell(x_t, h)
    assert head(h).accuracy(labels) == 1.0

    assert raises(lambda: rnn_cell(3, 4)(rand_tensor(2, 2)), ValueError)
    assert raises(lambda: rnn_cell(3, 4)(rand_tensor(2, 3), rand_tensor(3, 4)), ValueError)


def to_rows(t):
    return [t.data[n * t.shape[1]:(n + 1) * t.shape[1]] for n in range(t.shape[0])]


def ref_gate_inputs(cell, x_row, h_row):
    # x_row @ w_x + h_row @ w_h for every column, before any bias
    I, cols = cell.w_x.shape
    H = cell.w_h.shape[0]
    return [math.fsum([x_row[k] * cell.w_x.get_element(k, j) for k in range(I)]
                      + [h_row[k] * cell.w_h.get_element(k, j) for k in range(H)]) for j in range(cols)]


def ref_lstm_step(cell, x, h, c):
    # one step by hand, on lists of rows
    H = cell.w_h.shape[0]
    h_out, c_out = [], []
    for x_row, h_row, c_row in zip(x, h, c):
        pre = [v + b for v, b in zip(ref_gate_inputs(cell, x_row, h_row), cell.b.data)]
        i = [ref_sigmoid(v) for v in pre[:H]]
        f = [ref_sigmoid(v) for v in pre[H:2 * H]]
        g = [math.tanh(v) for v in pre[2 * H:3 * H]]
        o = [ref_sigmoid(v) for v in pre[3 * H:]]
        c_new = [f[j] * c_row[j] + i[j] * g[j] for j in range(H)]
        c_out.append(c_new)
        h_out.append([o[j] * math.tanh(c_new[j]) for j in range(H)])
    return h_out, c_out


def test_lstm_cell():
    random.seed(42)
    cell = lstm_cell(3, 4)
    assert [name for name, _ in cell.named_parameters()] == ["w_x", "w_h", "b"]
    assert cell.w_x.shape == (3, 16) and cell.w_h.shape == (4, 16) and cell.b.shape == (1, 16)
    # gates in the order i, f, g, o, and only the forget gate's bias starts at 1
    assert cell.b.data == [0.0] * 4 + [1.0] * 4 + [0.0] * 8
    assert repr(cell) == "LSTMCell(3, 4)"
    cell.b.data = [random.uniform(-1, 1) for _ in range(16)]

    x, h, c = rand_tensor(2, 3), rand_tensor(2, 4), rand_tensor(2, 4)
    h_new, c_new = cell(x, (h, c))
    assert h_new.shape == c_new.shape == (2, 4)
    ref_h, ref_c = ref_lstm_step(cell, to_rows(x), to_rows(h), to_rows(c))
    for n in range(2):
        for j in range(4):
            assert close(h_new.get_element(n, j), ref_h[n][j])
            assert close(c_new.get_element(n, j), ref_c[n][j])
    zeros = tensor([0.0] * 8, shape=(2, 4))
    h0, c0 = cell(x)
    h1, c1 = cell(x, (zeros, zeros))
    assert h0.data == h1.data and c0.data == c1.data

    def run(cell, sequence, state=None):
        for x_t in sequence:
            state = cell(x_t, state)
        return state

    # backprop through time, 4 steps back: grads for the weights, every input and the
    # starting state. the loss reads c as well as h, so both paths out of a step are checked
    sequence = [rand_tensor(2, 3) for _ in range(4)]
    y = rand_tensor(2, 4)
    loss = lambda state: state[0].mse_loss(y) + (state[1] * state[1]).mean()
    gradcheck(lambda *params: loss(run(cell, sequence)), *cell.parameters())
    gradcheck(lambda *inputs: loss(run(cell, inputs)), *sequence)
    gradcheck(lambda h, c: loss(run(cell, sequence, (h, c))), h, c)
    assert any(g != 0.0 for g in sequence[0].grad)

    # with the forget gate wide open and the input gate shut, c goes through every step
    # unchanged, and so does its gradient: dc_t/dc_(t-1) = f = 1
    cell.b.data = [-50.0] * 4 + [50.0] * 4 + [0.0] * 8
    c_start = rand_tensor(2, 4)
    _, c_end = run(cell, sequence, (rand_tensor(2, 4), c_start))
    assert all(abs(a - b) < 1e-12 for a, b in zip(c_end.data, c_start.data))
    c_end.sum().backward()
    assert all(abs(g - 1.0) < 1e-12 for g in c_start.grad)

    # the memory task from the rnn_cell test: read 6 random +-1 values, then say what the
    # first one was
    def make(n):
        rows = [[random.choice([-1.0, 1.0]) for _ in range(6)] for _ in range(n)]
        return [tensor([[r[t]] for r in rows]) for t in range(6)], [int(r[0] > 0) for r in rows]

    random.seed(43)
    cell, head = lstm_cell(1, 4), linear(4, 2)
    opt = Adam(cell.parameters() + head.parameters(), lr=0.05)
    for _ in range(60):
        inputs, labels = make(32)
        h, _ = run(cell, inputs)
        loss = head(h).log_softmax().nll_loss(labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    inputs, labels = make(200)
    h, _ = run(cell, inputs)
    assert head(h).accuracy(labels) == 1.0

    cell, x = lstm_cell(3, 4), rand_tensor(2, 3)
    assert raises_with(lambda: cell(rand_tensor(2, 2)), ValueError, "input shape (N, 3)")
    assert raises_with(lambda: cell(x, (rand_tensor(3, 4), rand_tensor(2, 4))), ValueError, "hidden shape (2, 4)")
    assert raises_with(lambda: cell(x, (rand_tensor(2, 4), rand_tensor(2, 5))), ValueError, "cell shape (2, 4)")


def ref_row_matmul(row, w):
    return [math.fsum(row[k] * w.get_element(k, j) for k in range(len(row))) for j in range(w.shape[1])]


def ref_gru_step(cell, x, h):
    # one step by hand, on lists of rows
    H = cell.w_h.shape[0]
    out = []
    for x_row, h_row in zip(x, h):
        gx = [v + b for v, b in zip(ref_row_matmul(x_row, cell.w_x), cell.b_x.data)]
        gh = [v + b for v, b in zip(ref_row_matmul(h_row, cell.w_h), cell.b_h.data)]
        r = [ref_sigmoid(gx[j] + gh[j]) for j in range(H)]
        z = [ref_sigmoid(gx[H + j] + gh[H + j]) for j in range(H)]
        n = [math.tanh(gx[2 * H + j] + r[j] * gh[2 * H + j]) for j in range(H)]
        out.append([(1 - z[j]) * n[j] + z[j] * h_row[j] for j in range(H)])
    return out


def test_gru_cell():
    random.seed(43)
    cell = gru_cell(3, 4)
    assert [name for name, _ in cell.named_parameters()] == ["w_x", "w_h", "b_x", "b_h"]
    assert cell.w_x.shape == (3, 12) and cell.w_h.shape == (4, 12)
    assert cell.b_x.data == cell.b_h.data == [0.0] * 12 and cell.b_x.shape == cell.b_h.shape == (1, 12)
    assert repr(cell) == "GRUCell(3, 4)"
    # different biases on the two sides, so a mix-up between them shows up in n
    cell.b_x.data = [random.uniform(-1, 1) for _ in range(12)]
    cell.b_h.data = [random.uniform(-1, 1) for _ in range(12)]

    x, h = rand_tensor(2, 3), rand_tensor(2, 4)
    out = cell(x, h)
    assert out.shape == (2, 4)
    ref = ref_gru_step(cell, to_rows(x), to_rows(h))
    for n in range(2):
        for j in range(4):
            assert close(out.get_element(n, j), ref[n][j])
    assert cell(x).data == cell(x, tensor([0.0] * 8, shape=(2, 4))).data

    def run(cell, sequence, h=None):
        for x_t in sequence:
            h = cell(x_t, h)
        return h

    # backprop through time, 4 steps back: grads for the weights, every input and the starting h
    sequence = [rand_tensor(2, 3) for _ in range(4)]
    y = rand_tensor(2, 4)
    gradcheck(lambda *params: run(cell, sequence).mse_loss(y), *cell.parameters())
    gradcheck(lambda *inputs: run(cell, inputs).mse_loss(y), *sequence)
    gradcheck(lambda h: run(cell, sequence, h).mse_loss(y), h)
    assert any(g != 0.0 for g in sequence[0].grad)

    # with the update gate shut (z = 1), h goes through every step unchanged, and so does
    # its gradient: dh_t/dh_(t-1) = z = 1
    cell.b_x.data = [0.0] * 4 + [50.0] * 4 + [0.0] * 4
    h_start = rand_tensor(2, 4)
    h_end = run(cell, sequence, h_start)
    assert all(abs(a - b) < 1e-12 for a, b in zip(h_end.data, h_start.data))
    h_end.sum().backward()
    assert all(abs(g - 1.0) < 1e-12 for g in h_start.grad)

    # the memory task from the rnn_cell test: read 6 random +-1 values, then say what the
    # first one was
    def make(n):
        rows = [[random.choice([-1.0, 1.0]) for _ in range(6)] for _ in range(n)]
        return [tensor([[r[t]] for r in rows]) for t in range(6)], [int(r[0] > 0) for r in rows]

    random.seed(44)
    cell, head = gru_cell(1, 4), linear(4, 2)
    opt = Adam(cell.parameters() + head.parameters(), lr=0.05)
    for _ in range(60):
        inputs, labels = make(32)
        loss = head(run(cell, inputs)).log_softmax().nll_loss(labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    inputs, labels = make(200)
    assert head(run(cell, inputs)).accuracy(labels) == 1.0

    cell, x = gru_cell(3, 4), rand_tensor(2, 3)
    assert raises_with(lambda: cell(rand_tensor(2, 2)), ValueError, "input shape (N, 3)")
    assert raises_with(lambda: cell(x, rand_tensor(3, 4)), ValueError, "hidden shape (2, 4)")


def ref_attention(q, k, v, causal):
    # one query row at a time, with math.exp
    T_q, d = q.shape
    T_k, d_v = v.shape
    out = []
    for i in range(T_q):
        # with fewer queries than keys, the queries are the last T_q positions
        visible = range(T_k - T_q + i + 1) if causal else range(T_k)
        scores = [math.fsum(q.get_element(i, c) * k.get_element(j, c) for c in range(d)) / math.sqrt(d)
                  for j in visible]
        top = max(scores)
        weights = [math.exp(s - top) for s in scores]
        total = math.fsum(weights)
        out += [math.fsum(w * v.get_element(j, c) for w, j in zip(weights, visible)) / total for c in range(d_v)]
    return out


def test_scaled_dot_product_attention():
    random.seed(24)
    q, k, v = rand_shape(3, 4, low=-2, high=2), rand_shape(5, 4, low=-2, high=2), rand_shape(5, 2)
    out = scaled_dot_product_attention(q, k, v)
    assert out.shape == (3, 2)
    assert all(close(a, b) for a, b in zip(out.data, ref_attention(q, k, v, causal=False)))

    # keys that all look the same get equal weight, so the output is the mean value row
    same_keys = tensor([[1.0, 0.5, -1.0, 2.0]] * 5)
    for row in range(3):
        for c in range(2):
            mean = math.fsum(v.get_element(j, c) for j in range(5)) / 5
            assert close(scaled_dot_product_attention(q, same_keys, v).get_element(row, c), mean)
    # a query that matches one key far better than the rest copies that key's value
    keys = tensor([[10.0, 0.0], [0.0, 10.0], [-10.0, 0.0]])
    values = tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    picked = scaled_dot_product_attention(tensor([[0.0, 10.0]]), keys, values)
    assert abs(picked.data[0] - 3.0) < 1e-12 and abs(picked.data[1] - 4.0) < 1e-12

    # causal: position i averages only values 0..i, so position 0 returns value 0 exactly
    T = 4
    q, k, v = rand_shape(T, 3), rand_shape(T, 3), rand_shape(T, 2)
    out = scaled_dot_product_attention(q, k, v, causal=True)
    assert all(close(a, b) for a, b in zip(out.data, ref_attention(q, k, v, causal=True)))
    assert close(out.data[0], v.data[0]) and close(out.data[1], v.data[1])

    # changing the last key and value can't change earlier outputs, and earlier outputs
    # send them no gradient
    k2 = tensor(k.data[:9] + [5.0, -5.0, 5.0], shape=(T, 3))
    v2 = tensor(v.data[:6] + [100.0, -100.0], shape=(T, 2))
    changed = scaled_dot_product_attention(q, k2, v2, causal=True)
    assert changed.data[:6] == out.data[:6] and changed.data[6:] != out.data[6:]
    early = scaled_dot_product_attention(q, k, v, causal=True)[:3]
    early.sum().backward()
    assert k.grad[9:] == [0.0] * 3 and v.grad[6:] == [0.0] * 2
    assert any(g != 0.0 for g in k.grad[:9])

    # leading dims: each (batch, head) slice is attended separately
    q, k, v = rand_shape(2, 2, 4, 3), rand_shape(2, 2, 4, 3), rand_shape(2, 2, 4, 2)
    for causal in [False, True]:
        out = scaled_dot_product_attention(q, k, v, causal=causal)
        assert out.shape == (2, 2, 4, 2)
        for b in range(2):
            for h in range(2):
                one = scaled_dot_product_attention(q[b, h], k[b, h], v[b, h], causal=causal)
                assert out[b, h].data == one.data
        r = rand_shape(2, 2, 4, 2)
        gradcheck(lambda a, b, c: (scaled_dot_product_attention(a, b, c, causal=causal) * r).sum(), q, k, v)

    # causal with fewer queries than keys: the queries are the last positions, so they give
    # the same rows as the end of a full causal pass. that's what generating with cached keys needs
    q, k, v = rand_shape(3, 4), rand_shape(5, 4), rand_shape(5, 2)
    out = scaled_dot_product_attention(q, k, v, causal=True)
    assert all(close(a, b) for a, b in zip(out.data, ref_attention(q, k, v, True)))
    full_q = concat([rand_shape(2, 4), q])
    assert all(close(a, b) for a, b in zip(out.data, scaled_dot_product_attention(full_q, k, v, causal=True)[2:].data))
    assert scaled_dot_product_attention(q[2:], k, v, causal=True).data == scaled_dot_product_attention(q[2:], k, v).data
    r = rand_shape(3, 2)
    gradcheck(lambda a, b, c: (scaled_dot_product_attention(a, b, c, causal=True) * r).sum(), q, k, v)
    assert raises(lambda: scaled_dot_product_attention(q, rand_shape(5, 3), v), ValueError)
    assert raises(lambda: scaled_dot_product_attention(q, k, rand_shape(4, 2)), ValueError)
    assert raises_with(lambda: scaled_dot_product_attention(k, q, rand_shape(3, 2), causal=True), ValueError, "at most as many queries")
    assert raises(lambda: scaled_dot_product_attention(rand_shape(2, 3, 4), rand_shape(1, 3, 4), rand_shape(1, 3, 4)), ValueError)


def test_linear_with_leading_dims():
    random.seed(25)
    layer = linear(4, 3)
    layer.b.data = [0.5, -1.0, 2.0]
    x = rand_shape(2, 5, 4)
    out = layer(x)
    assert out.shape == (2, 5, 3)
    # same as applying the layer to each (5, 4) slice, or to every row on its own
    for n in range(2):
        assert out[n].data == layer(x[n]).data
    assert layer(x[1, 2]).shape == (3,) and layer(x[1, 2]).data == out[1, 2].data
    # 2-d inputs keep the plain matmul + bias graph
    assert layer(x[0])._op == "+"

    y = rand_shape(2, 5, 3)
    gradcheck(lambda a, w, b: layer(a).mse_loss(y), x, layer.w, layer.b)
    assert raises(lambda: layer(rand_shape(2, 5, 3)), ValueError)


def ref_project(layer, rows):
    return [[math.fsum(r[i] * layer.w.get_element(i, j) for i in range(len(r))) + layer.b.data[j]
             for j in range(layer.w.shape[1])] for r in rows]


def ref_rope(rows, head_dim):
    # turns each head's pairs of features at position t by t / 10000^(2i / head_dim)
    out = []
    for t, r in enumerate(rows):
        row = []
        for j in range(0, len(r), 2):
            a = t / 10000 ** ((j % head_dim) / head_dim)
            row += [r[j] * math.cos(a) - r[j + 1] * math.sin(a), r[j] * math.sin(a) + r[j + 1] * math.cos(a)]
        out.append(row)
    return out


def ref_mha(mha, rows, causal):
    # one sequence, a list of rows: project by hand, attend in each head's slice of the
    # features, put the heads side by side and project again. with fewer key and value
    # heads, query head h uses key and value head h // G
    H = mha.num_heads
    G = H // mha.num_kv_heads
    head_dim = len(rows[0]) // H
    q, k, v = ref_project(mha.q_proj, rows), ref_project(mha.k_proj, rows), ref_project(mha.v_proj, rows)
    if mha.rope:
        q, k = ref_rope(q, head_dim), ref_rope(k, head_dim)
    heads = []
    for h in range(H):
        cut = lambda m, j: tensor([r[j * head_dim:(j + 1) * head_dim] for r in m])
        heads.append(ref_attention(cut(q, h), cut(k, h // G), cut(v, h // G), causal))
    merged = [[heads[h][t * head_dim + c] for h in range(H) for c in range(head_dim)] for t in range(len(rows))]
    return ref_project(mha.out_proj, merged)


def test_multi_head_attention():
    random.seed(26)
    B, T, D, H = 2, 4, 6, 3
    mha = multi_head_attention(D, num_heads=H)
    assert [name for name, _ in mha.named_parameters()] == [
        f"{proj}.{p}" for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] for p in ["w", "b"]]
    for p in mha.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]
    x = rand_shape(B, T, D)

    outputs = {}
    for causal in [False, True]:
        out = mha(x, causal=causal)
        assert out.shape == (B, T, D)
        for b in range(B):
            rows = [[x.get_element(b, t, c) for c in range(D)] for t in range(T)]
            expected = ref_mha(mha, rows, causal)
            for t in range(T):
                for c in range(D):
                    assert close(out.get_element(b, t, c), expected[t][c], abs_tol=1e-12)
        outputs[causal] = out

    # causal: changing the last position can't change the outputs before it
    later = tensor(x.data[:], shape=x.shape)
    for b in range(B):
        for c in range(D):
            later.data[(b * T + T - 1) * D + c] += 1.0
    changed = mha(later, causal=True)
    for b in range(B):
        assert changed[b, :T - 1].data == outputs[True][b, :T - 1].data
        assert changed[b, T - 1].data != outputs[True][b, T - 1].data
    assert mha(later)[0, 0].data != outputs[False][0, 0].data

    small = multi_head_attention(4, num_heads=2)
    x, y = rand_shape(2, 3, 4), rand_shape(2, 3, 4)
    for causal in [False, True]:
        gradcheck(lambda a, *params: small(a, causal).mse_loss(y), x, *small.parameters())

    assert raises(lambda: multi_head_attention(6, num_heads=4), ValueError)
    assert raises(lambda: small(rand_shape(3, 4)), ValueError)
    assert raises(lambda: small(rand_shape(2, 3, 5)), ValueError)

    # rope: queries and keys turned by position in every head, against the same reference
    # with the turning done by hand
    rope = multi_head_attention(8, num_heads=2, rope=True)
    assert repr(rope) == "MultiHeadAttention(dim=8, num_heads=2, rope=True)" and repr(small) == "MultiHeadAttention(dim=4, num_heads=2)"
    for p in rope.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]
    x = rand_shape(2, 5, 8)
    for causal in [False, True]:
        out = rope(x, causal=causal)
        for b in range(2):
            rows = [[x.get_element(b, t, c) for c in range(8)] for t in range(5)]
            expected = ref_mha(rope, rows, causal)
            assert all(close(out.get_element(b, t, c), expected[t][c], abs_tol=1e-12) for t in range(5) for c in range(8))
    # position 0 isn't turned, so one position on its own gives the same as without rope
    plain = multi_head_attention(8, num_heads=2)
    for p, q in zip(plain.parameters(), rope.parameters()):
        p.data = q.data[:]
    one = rand_shape(2, 1, 8)
    assert all(close(a, b, abs_tol=1e-15) for a, b in zip(rope(one).data, plain(one).data))
    assert not all(close(a, b) for a, b in zip(rope(x).data, plain(x).data))
    small_rope = multi_head_attention(4, num_heads=2, rope=True)
    for causal in [False, True]:
        gradcheck(lambda a, *params: small_rope(a, causal).mse_loss(y), x[:, :3, :4], *small_rope.parameters())
    assert raises_with(lambda: multi_head_attention(6, num_heads=2, rope=True), ValueError, "even")
    assert raises_with(lambda: multi_head_attention(8, num_heads=2, rope=1), ValueError, "True or False")


def test_grouped_query_attention():
    random.seed(65)
    B, T, D, H = 2, 5, 8, 4
    x = rand_shape(B, T, D)
    for kv, rope in [(2, False), (1, False), (2, True)]:
        gqa = multi_head_attention(D, num_heads=H, rope=rope, num_kv_heads=kv)
        # key and value layers only make kv heads of D // H = 2 features
        assert gqa.q_proj.w.shape == (D, D) and gqa.k_proj.w.shape == gqa.v_proj.w.shape == (D, 2 * kv)
        for p in gqa.parameters():
            p.data = [random.uniform(-1, 1) for _ in p.data]
        for causal in [False, True]:
            out = gqa(x, causal=causal)
            assert out.shape == (B, T, D)
            for b in range(B):
                rows = [[x.get_element(b, t, c) for c in range(D)] for t in range(T)]
                expected = ref_mha(gqa, rows, causal)
                assert all(close(out.get_element(b, t, c), expected[t][c], abs_tol=1e-12)
                           for t in range(T) for c in range(D))

    # the same as ordinary attention whose key and value weights are copied across each
    # group: query heads 0, 1 get kv head 0, heads 2, 3 get kv head 1
    gqa = multi_head_attention(D, num_heads=H, num_kv_heads=2)
    full = multi_head_attention(D, num_heads=H)
    for p in gqa.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]
    full.q_proj, full.out_proj = gqa.q_proj, gqa.out_proj
    for name in ["k_proj", "v_proj"]:
        small, big = getattr(gqa, name), getattr(full, name)
        src = [(h // 2) * 2 + c for h in range(H) for c in range(2)]  # column in small for each column in big
        big.w.data = [small.w.get_element(i, src[j]) for i in range(D) for j in range(D)]
        big.b.data = [small.b.data[src[j]] for j in range(D)]
    for causal in [False, True]:
        assert all(close(a, b, abs_tol=1e-12) for a, b in zip(gqa(x, causal).data, full(x, causal).data))
    # num_kv_heads equal to num_heads is plain attention
    same = multi_head_attention(D, num_heads=H, num_kv_heads=H)
    assert same.k_proj.w.shape == (D, D) and repr(same) == "MultiHeadAttention(dim=8, num_heads=4)"
    assert repr(gqa) == "MultiHeadAttention(dim=8, num_heads=4, num_kv_heads=2)"

    # grads, including back through the sharing into the smaller key and value layers
    y = rand_shape(2, 3, 8)
    small = multi_head_attention(8, num_heads=4, rope=True, num_kv_heads=2)
    for causal in [False, True]:
        gradcheck(lambda a, *params: small(a, causal).mse_loss(y), rand_shape(2, 3, 8), *small.parameters())

    # the cache holds only the kv heads, and feeding pieces matches one causal pass
    cache = {}
    pieces = [small(x[:, a:b], True, cache) for a, b in [(0, 2), (2, 3), (3, 5)]]
    whole = small(x, causal=True)
    assert all(close(a, b, abs_tol=1e-12) for a, b in zip(concat(pieces, axis=1).data, whole.data))
    assert cache["k"].shape == cache["v"].shape == (2, 2, 5, 2)

    assert raises_with(lambda: multi_head_attention(8, num_heads=4, num_kv_heads=3), ValueError, "divides")
    assert raises_with(lambda: multi_head_attention(8, num_heads=4, num_kv_heads=0), ValueError, "divides")
    assert raises_with(lambda: multi_head_attention(8, num_heads=4, num_kv_heads=8), ValueError, "divides")
    assert raises_with(lambda: multi_head_attention(8, num_heads=4, num_kv_heads=True), ValueError, "divides")


def test_swiglu():
    random.seed(29)
    layer = swiglu(4, hidden=6)
    assert [name for name, _ in layer.named_parameters()] == ["gate.w", "gate.b", "up.w", "up.b", "down.w", "down.b"]
    assert layer.gate.w.shape == layer.up.w.shape == (4, 6) and layer.down.w.shape == (6, 4)
    assert repr(layer) == "SwiGLU(dim=4, hidden=6)"
    for p in layer.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]

    # against the formula, one row at a time with math.exp
    x = rand_shape(2, 3, 4)
    out = layer(x)
    assert out.shape == (2, 3, 4)
    def project(lin, row):
        n_out = lin.w.shape[1]
        return [math.fsum(row[i] * lin.w.data[i * n_out + j] for i in range(len(row))) + lin.b.data[j] for j in range(n_out)]
    expected = []
    for r in range(6):
        row = x.data[r * 4:(r + 1) * 4]
        g, u = project(layer.gate, row), project(layer.up, row)
        expected += project(layer.down, [a / (1 + math.exp(-a)) * b for a, b in zip(g, u)])
    assert all(close(a, b) for a, b in zip(out.data, expected))

    r = rand_shape(2, 3, 4)
    gradcheck(lambda t: (layer(t) * r).sum(), x)
    gradcheck(lambda *params: (layer(x) * r).sum(), *layer.parameters())

    # where the gate is shut, silu(gate) = 0 and only down's bias comes out
    layer.gate.w.data = [0.0] * 24
    layer.gate.b.data = [-1000.0] * 6
    assert all(close(a, b, abs_tol=1e-12) for a, b in zip(layer(x).data, layer.down.b.data * 6))

    # the default hidden size gives about as many weights as the gelu MLP in transformer_block
    def count(m):
        return sum(len(p.data) for p in m.parameters())
    ff, block = swiglu(32), transformer_block(32, 4)
    assert ff.gate.w.shape == (32, 85) and abs(count(ff) - count(block.mlp)) < 0.01 * count(block.mlp)

    for bad in [0, -3, 2.5, True]:
        assert raises_with(lambda: swiglu(4, hidden=bad), ValueError, "hidden")


def ref_layer_norm(ln, rows):
    out = []
    for r in rows:
        mean = math.fsum(r) / len(r)
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in r) / len(r) + ln.eps)
        out.append([(v - mean) / std * ln.gamma.data[j] + ln.beta.data[j] for j, v in enumerate(r)])
    return out


def test_transformer_block():
    random.seed(32)
    B, T, D, H = 2, 4, 6, 2
    block = transformer_block(D, num_heads=H, hidden=8)
    assert [name for name, _ in block.named_parameters()] == (
        ["ln1.gamma", "ln1.beta"]
        + [f"attn.{proj}.{p}" for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] for p in ["w", "b"]]
        + ["ln2.gamma", "ln2.beta"]
        + [f"mlp.layers.{i}.{p}" for i in range(2) for p in ["w", "b"]])
    assert block.mlp.layers[0].w.shape == (6, 8)
    assert transformer_block(8, num_heads=2).mlp.layers[0].w.shape == (8, 32)
    for p in block.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]
    x = rand_shape(B, T, D)

    k = math.sqrt(2 / math.pi)
    gelu = lambda v: 0.5 * v * (1 + math.tanh(k * (v + 0.044715 * v ** 3)))
    add = lambda m, n: [[u + w for u, w in zip(r, s)] for r, s in zip(m, n)]

    # reference for one sequence, both residual steps written out by hand
    def ref_block(rows, causal):
        rows = add(rows, ref_mha(block.attn, ref_layer_norm(block.ln1, rows), causal))
        hidden = ref_project(block.mlp.layers[0], ref_layer_norm(block.ln2, rows))
        return add(rows, ref_project(block.mlp.layers[1], [[gelu(v) for v in r] for r in hidden]))

    outputs = {}
    for causal in [False, True]:
        out = block(x, causal=causal)
        assert out.shape == (B, T, D)
        for b in range(B):
            rows = [[x.get_element(b, t, c) for c in range(D)] for t in range(T)]
            expected = ref_block(rows, causal)
            for t in range(T):
                for c in range(D):
                    assert close(out.get_element(b, t, c), expected[t][c], abs_tol=1e-12)
        outputs[causal] = out

    # causal: the mlp works on each position alone, so changing the last position still
    # can't reach the outputs before it. the change differs per feature, since layer norm
    # would erase the same shift added to every feature
    later = tensor(x.data[:], shape=x.shape)
    for b in range(B):
        for c in range(D):
            later.data[(b * T + T - 1) * D + c] += random.uniform(-1, 1)
    changed = block(later, causal=True)
    for b in range(B):
        assert changed[b, :T - 1].data == outputs[True][b, :T - 1].data
        assert changed[b, T - 1].data != outputs[True][b, T - 1].data
    assert block(later)[0, 0].data != outputs[False][0, 0].data

    # with the last weights of both sub-layers at zero they add nothing: the block passes x
    # through unchanged and the gradient reaches x along the residual path alone. the zeroed
    # weights still get gradients, so training can move them away from zero
    for layer in [block.attn.out_proj, block.mlp.layers[1]]:
        layer.w.data = [0.0] * len(layer.w.data)
        layer.b.data = [0.0] * len(layer.b.data)
    x = rand_shape(B, T, D)
    out = block(x, causal=True)
    assert out.data == x.data
    out.sum().backward()
    assert x.grad == [1.0] * len(x.data)
    assert any(g != 0 for g in block.attn.out_proj.w.grad)
    assert any(g != 0 for g in block.mlp.layers[1].w.grad)

    small = transformer_block(4, num_heads=2, hidden=6)
    for p in small.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]
    x, y = rand_shape(2, 3, 4), rand_shape(2, 3, 4)
    for causal in [False, True]:
        gradcheck(lambda a, *params: small(a, causal).mse_loss(y), x, *small.parameters())

    assert raises(lambda: transformer_block(4, num_heads=3), ValueError)
    for bad in [0, -1, 2.5, True]:
        assert raises(lambda: transformer_block(4, num_heads=2, hidden=bad), ValueError)
    assert raises(lambda: small(rand_shape(3, 4)), ValueError)
    assert raises(lambda: small(rand_shape(2, 3, 5)), ValueError)

    # the LLaMA-style options: rms_norm, swiglu and rope, each against a reference by hand
    llama = transformer_block(8, num_heads=2, hidden=10, norm="rms", mlp="swiglu", rope=True)
    assert [name for name, _ in llama.named_parameters()] == (
        ["ln1.gamma"]
        + [f"attn.{proj}.{p}" for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] for p in ["w", "b"]]
        + ["ln2.gamma"]
        + [f"mlp.{proj}.{p}" for proj in ["gate", "up", "down"] for p in ["w", "b"]])
    assert repr(llama) == "TransformerBlock(dim=8, num_heads=2, hidden=10, norm='rms', mlp='swiglu', rope=True)"
    assert repr(transformer_block(8, 2, rope=True)) == "TransformerBlock(dim=8, num_heads=2, hidden=32, rope=True)"
    assert repr(transformer_block(8, 2)) == "TransformerBlock(dim=8, num_heads=2, hidden=32)"
    assert transformer_block(12, 2, mlp="swiglu").mlp.gate.w.shape == (12, 32)
    for p in llama.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]

    def ref_rms(norm, rows):
        return [[v / math.sqrt(math.fsum(u * u for u in r) / len(r) + norm.eps) * norm.gamma.data[j]
                 for j, v in enumerate(r)] for r in rows]

    def ref_llama(rows, causal):
        rows = add(rows, ref_mha(llama.attn, ref_rms(llama.ln1, rows), causal))
        h = ref_rms(llama.ln2, rows)
        g, u = ref_project(llama.mlp.gate, h), ref_project(llama.mlp.up, h)
        gated = [[a / (1 + math.exp(-a)) * c for a, c in zip(gr, ur)] for gr, ur in zip(g, u)]
        return add(rows, ref_project(llama.mlp.down, gated))

    x = rand_shape(2, 5, 8)
    for causal in [False, True]:
        out = llama(x, causal=causal)
        for b in range(2):
            rows = [[x.get_element(b, t, c) for c in range(8)] for t in range(5)]
            expected = ref_llama(rows, causal)
            assert all(close(out.get_element(b, t, c), expected[t][c], abs_tol=1e-12) for t in range(5) for c in range(8))
    later = tensor(x.data[:], shape=x.shape)
    later.data[-1] += 1.0
    assert llama(later, causal=True)[:, :4].data == llama(x, causal=True)[:, :4].data

    small = transformer_block(4, num_heads=2, hidden=6, norm="rms", mlp="swiglu", rope=True)
    for p in small.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]
    x, y = rand_shape(2, 3, 4), rand_shape(2, 3, 4)
    gradcheck(lambda a, *params: small(a, True).mse_loss(y), x, *small.parameters())
    # each option also works on its own
    for kwargs in [{"norm": "rms"}, {"mlp": "swiglu"}, {"rope": True}]:
        block = transformer_block(4, num_heads=2, **kwargs)
        assert block(x, causal=True).shape == (2, 3, 4)

    assert raises_with(lambda: transformer_block(4, 2, norm="batch"), ValueError, "norm")
    assert raises_with(lambda: transformer_block(4, 2, mlp="relu"), ValueError, "mlp")
    assert raises_with(lambda: transformer_block(4, 2, mlp="swiglu", hidden=0), ValueError, "hidden")
    assert raises_with(lambda: transformer_block(6, 2, rope=True), ValueError, "even")

    # num_kv_heads: the block's attention is grouped-query, and the block is still
    # x + attn(ln1(x)) then + mlp(ln2(.)), with that attention
    gqa = transformer_block(8, num_heads=4, hidden=10, norm="rms", mlp="swiglu", rope=True, num_kv_heads=2)
    assert gqa.attn.num_kv_heads == 2 and gqa.attn.num_heads == 4
    assert gqa.attn.k_proj.w.shape == gqa.attn.v_proj.w.shape == (8, 4)
    assert repr(gqa) == "TransformerBlock(dim=8, num_heads=4, hidden=10, norm='rms', mlp='swiglu', rope=True, num_kv_heads=2)"
    assert repr(transformer_block(8, 4, num_kv_heads=4)) == "TransformerBlock(dim=8, num_heads=4, hidden=32)"
    for p in gqa.parameters():
        p.data = [random.uniform(-1, 1) for _ in p.data]
    hand = multi_head_attention(8, 4, rope=True, num_kv_heads=2)
    for (_, mine), (_, theirs) in zip(hand.named_parameters(), gqa.attn.named_parameters()):
        mine.data = theirs.data[:]
    x = rand_shape(2, 5, 8)
    for causal in [False, True]:
        h = x + hand(gqa.ln1(x), causal)
        expected = h + gqa.mlp(gqa.ln2(h))
        out = gqa(x, causal=causal)
        assert all(close(u, v, abs_tol=1e-12) for u, v in zip(out.data, expected.data))
    # with 1 kv head every query head shares it, and it still trains
    mqa = transformer_block(4, num_heads=2, hidden=6, num_kv_heads=1)
    y = rand_shape(2, 3, 4)
    gradcheck(lambda a, *params: mqa(a, True).mse_loss(y), rand_shape(2, 3, 4), *mqa.parameters())
    assert raises_with(lambda: transformer_block(8, 4, num_kv_heads=3), ValueError, "num_kv_heads")


def test_kv_cache():
    random.seed(34)
    def close_all(a, b):
        return len(a.data) == len(b.data) and all(close(u, v, abs_tol=1e-12) for u, v in zip(a.data, b.data))

    # feeding a sequence in pieces with a cache gives the same rows as one causal pass,
    # with and without rope, for attention and for whole blocks
    x = rand_shape(2, 7, 8)
    layers = [multi_head_attention(8, 2), multi_head_attention(8, 2, rope=True),
              transformer_block(8, 2, norm="rms", mlp="swiglu", rope=True)]
    for layer in layers:
        full = layer(x, causal=True)
        cache = {}
        pieces = [layer(x[:, a:b], True, cache) for a, b in [(0, 3), (3, 4), (4, 7)]]
        assert close_all(concat(pieces, axis=1), full)
        attn = layer.attn if isinstance(layer, transformer_block) else layer
        assert cache["seen"] == 7 and cache["k"].shape == cache["v"].shape == (2, 2, 7, 4)
        # gradients flow through the cached keys and values too
        r = rand_shape(2, 7, 8)
        def in_pieces(a):
            c = {}
            return (concat([layer(a[:, :3], True, c), layer(a[:, 3:], True, c)], axis=1) * r).sum()
        gradcheck(in_pieces, x)

    # cutting the cache to the last 3 positions gives a sliding window of 4: each new token's
    # output is the last row of a fresh pass over its 4-token window. with rope that works
    # because the scores only depend on how far apart tokens are, and "seen" keeps the real
    # positions. without rope there are no positions inside attention at all; a model with
    # learned positions would have to add the right ones itself
    for layer in [layers[0], layers[2]]:
        cache = {}
        for t in range(7):
            out = layer(x[:, t:t + 1], True, cache)
            cache["k"], cache["v"] = cache["k"][:, :, -3:], cache["v"][:, :, -3:]
            window = layer(x[:, max(0, t - 3):t + 1], causal=True)
            assert close_all(out, window[:, -1:])
        assert cache["seen"] == 7

    # a grouped-query block caches only its kv heads: 2 of 4, so half the size
    gqa = transformer_block(8, 4, norm="rms", mlp="swiglu", rope=True, num_kv_heads=2)
    full = gqa(x, causal=True)
    cache = {}
    pieces = [gqa(x[:, a:b], True, cache) for a, b in [(0, 2), (2, 7)]]
    assert close_all(concat(pieces, axis=1), full)
    assert cache["seen"] == 7 and cache["k"].shape == cache["v"].shape == (2, 2, 7, 2)

    assert raises_with(lambda: layers[0](x, True, cache=[]), ValueError, "cache must be a dict")


def ref_sample(row, temperature, top_k, rng, top_p=None):
    # math.exp weights that aren't normalized, and u scaled up to their total instead
    V = len(row)
    keep = sorted(range(V), key=lambda i: (-row[i], i))[:top_k or V]
    top = max(row[i] for i in keep)
    weights = [math.exp((row[i] - top) / temperature) if i in keep else 0.0 for i in range(V)]
    if top_p is not None:
        # keep is already highest first
        total = math.fsum(weights)
        for n in range(1, len(keep) + 1):
            if math.fsum(weights[i] for i in keep[:n]) / total >= top_p:
                break
        weights = [w if i in keep[:n] else 0.0 for i, w in enumerate(weights)]
    u = rng.random() * math.fsum(weights)
    end = 0.0
    for i, w in enumerate(weights):
        end += w
        if u < end:
            return i


def test_sample():
    random.seed(33)
    inf = float("-inf")
    z = [1.0, 2.0, 0.5, -1.0, 0.0, 2.0]
    probs = [math.exp(v) / math.fsum(math.exp(w) for w in z) for v in z]

    # each id comes up as often as its softmax probability says. the count of id i out of
    # N draws is binomial, so it stays within 5 standard deviations of N * p_i
    N = 10000
    picks = sample(tensor([z] * N))
    assert len(picks) == N and all(isinstance(i, int) for i in picks)
    for i, p in enumerate(probs):
        assert abs(picks.count(i) - N * p) < 5 * math.sqrt(N * p * (1 - p)), (i, picks.count(i), N * p)

    # draw for draw the same as the reference, given the same random numbers
    for temperature in [0.3, 1.0, 2.5]:
        for top_k in [None, 1, 2, 3, 6, 10]:
            got = sample(tensor([z] * 200), temperature, top_k, rng=random.Random(5))
            ref_rng = random.Random(5)
            assert got == [ref_sample(z, temperature, top_k, ref_rng) for _ in range(200)], (temperature, top_k)

    # and with top_p
    for temperature in [0.3, 1.0, 2.5]:
        for top_k, top_p in [(None, 0.3), (None, 0.5), (None, 0.8), (None, 0.95), (None, 1.0), (3, 0.8), (4, 0.6)]:
            got = sample(tensor([z] * 200), temperature, top_k, top_p, rng=random.Random(6))
            ref_rng = random.Random(6)
            assert got == [ref_sample(z, temperature, top_k, ref_rng, top_p) for _ in range(200)], (temperature, top_k, top_p)

    # top_p: the top ids' probabilities add up 0.36, 0.72, 0.85, 0.93, 0.98, 1. with top_p 0.8
    # ids 1, 5 and 0 are kept, and drawn as often as their probabilities scaled up to add to 1
    picks = sample(tensor([z] * N), top_p=0.8)
    kept = probs[1] + probs[5] + probs[0]
    assert set(picks) == {0, 1, 5}
    for i in [0, 1, 5]:
        p = probs[i] / kept
        assert abs(picks.count(i) - N * p) < 5 * math.sqrt(N * p * (1 - p)), (i, picks.count(i), N * p)
    # it's "at least top_p", so a top_p equal to the top probability keeps only that id
    assert sample(tensor([z] * 100), top_p=tensor(z).softmax().data[1]) == [1] * 100
    assert set(sample(tensor([z] * 200), top_p=0.5)) == {1, 5}
    # it applies after top_k: of ids 1, 5 and 0, the first two already make up 0.84
    assert set(sample(tensor([z] * 200), top_k=3, top_p=0.8)) == {1, 5}
    # and after temperature: at 0.3 the two top ids hold 0.98 of the probability
    assert set(sample(tensor([z] * 400), temperature=0.3, top_p=0.95)) == {1, 5}
    # unlike top_k, how many ids it keeps depends on how sure the model is
    sure, unsure = [5.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6
    assert set(sample(tensor([sure] * 600), top_p=0.9)) == {0}
    assert set(sample(tensor([unsure] * 600), top_p=0.9)) == set(range(6))
    assert len(set(sample(tensor([sure] * 600), top_k=2))) == len(set(sample(tensor([unsure] * 600), top_k=2))) == 2
    # top_p never brings back a -inf score
    picks = sample(tensor([[inf, 0.0, 0.0, inf]] * 200), top_p=0.99)
    assert set(picks) == {1, 2}

    # top_k: ids 1 and 5 tie for the top score, and on ties the lower index is kept
    assert set(sample(tensor([z] * 200), top_k=2)) == {1, 5}
    assert sample(tensor([z] * 50), top_k=1) == [1] * 50

    # temperature 0 takes the top score, the first on ties, without using up a random number
    state = random.getstate()
    assert sample(tensor(z), temperature=0) == 1
    assert sample(tensor([z, [0.0, -1.0, 3.0, 1.0, 0.0, 0.0]]), temperature=0) == [1, 2]
    assert random.getstate() == state

    # every row draws from its own scores, and a -inf score is never picked
    picks = sample(tensor([[inf, inf, 0.0], [0.0, inf, inf], [0.0, inf, 0.0]] * 100))
    assert picks[0::3] == [2] * 100 and picks[1::3] == [0] * 100 and set(picks[2::3]) == {0, 2}

    # these probabilities add up to 0.9999999999999998 after rounding, so the largest u that
    # random() gives lands past the end. it goes to the last id that can be picked
    class largest_u:
        def random(self):
            return 1 - 2 ** -53
    assert sample(tensor([2.9, -2.8, -2.9, inf]), rng=largest_u()) == 2

    for bad in [-0.5, True, "1", float("inf"), float("nan")]:
        assert raises(lambda: sample(tensor(z), temperature=bad), ValueError)
    for bad in [0, -2, 1.5, True]:
        assert raises(lambda: sample(tensor(z), top_k=bad), ValueError)
    for bad in [0, 0.0, -0.1, 1.01, True, "0.5", float("nan")]:
        assert raises_with(lambda: sample(tensor(z), top_p=bad), ValueError, "top_p")
    assert raises(lambda: sample(tensor(2.0)), ValueError)
    assert raises(lambda: sample(tensor([[z]])), ValueError)
    assert raises(lambda: sample(tensor([[0.0, 1.0], [inf, inf]])), ValueError)


def test_no_grad():
    random.seed(0)
    x = tensor([[0.5, -1.0, 2.0], [1.5, 0.3, -0.7]])
    w = tensor([[0.2, -0.4], [1.1, 0.6], [-0.3, 0.9]])
    f = lambda: ((x @ w).tanh() * 2.0 + 1.0).log_softmax().sum()
    expected = f().data

    # same values, but no graph: the result has no inputs and backward() reaches nothing
    with no_grad():
        assert not is_grad_enabled()
        out = f()
    assert is_grad_enabled()
    assert out.data == expected
    assert out._prev == set() and out._op == ''
    out._backward()
    out.backward()
    assert x.grad == [0.0] * 6 and w.grad == [0.0] * 6

    # a result made inside is a constant to a graph built later
    with no_grad():
        c = x * 3.0
    y = tensor([[1.0, 2.0, -1.0], [0.5, -0.5, 4.0]])
    (c * y).sum().backward()
    assert y.grad == c.data
    assert x.grad == [0.0] * 6

    # a graph built outside still backpropagates inside
    y.grad = [0.0] * 6
    loss = (x * y).sum()
    with no_grad():
        loss.backward()
    assert x.grad == y.data and y.grad == x.data

    # the old setting comes back after nested blocks and after an error
    with no_grad():
        with no_grad():
            pass
        assert not is_grad_enabled()
    assert is_grad_enabled()
    try:
        with no_grad():
            raise KeyError("boom")
    except KeyError:
        pass
    assert is_grad_enabled()

    # switching must not write to the tensor class, see the comment on _grad_enabled
    before = dict(vars(tensor))
    with no_grad():
        assert dict(vars(tensor)) == before

    # without the graph, a result doesn't keep its inputs alive
    a = tensor([1.0, 2.0])
    kept = weakref.ref(a)
    b = (a * 2.0).exp()
    del a
    gc.collect()
    assert kept() is not None
    a = tensor([1.0, 2.0])
    gone = weakref.ref(a)
    with no_grad():
        b = (a * 2.0).exp()
    del a
    gc.collect()
    assert gone() is None
    assert all(close(v, math.exp(2.0 * k)) for v, k in zip(b.data, [1.0, 2.0]))

    # a whole model gives the same output, and its parameters get no grads
    block = transformer_block(8, 2)
    h = tensor([[[random.uniform(-1, 1) for _ in range(8)] for _ in range(3)] for _ in range(2)])
    expected = block(h, causal=True).data
    with no_grad():
        out = block(h, causal=True)
    assert out.data == expected and out._prev == set()
    out.sum().backward()
    assert all(g == 0.0 for p in block.parameters() for g in p.grad)


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
