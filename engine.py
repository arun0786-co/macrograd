# ops record the graph only while this is True. no_grad() switches it off.
# it's a module variable, not a tensor class attribute, because python resets its
# attribute caches for a class whenever one of its class attributes changes, and after
# about a thousand changes it stops caching that class. gradcheck switches this twice
# per input value, and tensor methods ran about 50% slower once that limit was hit
_grad_enabled = True


def is_grad_enabled():
    return _grad_enabled


PI = 3.141592653589793


class tensor:
    def __init__(self, data, shape=None, children=(), op=''):
        if shape is None:
            flat_data, inferred_shape = self._parse_input(data)
            self.data = flat_data
            self.shape = inferred_shape
        else:
            self.data = list(data)
            self.shape = tuple(shape)

        size = 1
        for dim in self.shape:
            size *= dim
        if size != len(self.data):
            raise ValueError(f"{len(self.data)} values don't fit shape {self.shape}")

        self.grad = [0.0] * len(self.data)
        
        self.strides = self._compute_strides(self.shape)
        # inside no_grad() a result keeps no link to its inputs, so it's a constant:
        # backward() stops at it, and the inputs can be freed once nothing else uses them
        self._prev = set(children) if _grad_enabled else set()
        self._op = op if _grad_enabled else ''
        self._backward = lambda: None

    @property
    def _backward(self):
        return self._backward_fn

    @_backward.setter
    def _backward(self, fn):
        # every op sets out._backward = _backward right after making out. that function
        # adds to the inputs' grads, so it holds on to the inputs as well. inside no_grad()
        # it's dropped and out keeps one that does nothing
        self._backward_fn = fn if _grad_enabled else (lambda: None)

    @staticmethod
    def _taylor_exp(x, terms=15):
        # the series is only accurate near 0, so use exp(-x) = 1/exp(x)
        # and exp(x) = exp(x/2)^2 to bring x into [0, 0.5] first
        if x < 0:
            return 1.0 / tensor._taylor_exp(-x, terms)
        if x > 710.0:
            return float('inf')

        halvings = 0
        while x > 0.5:
            x /= 2.0
            halvings += 1

        result = 1.0
        current_term = 1.0

        for i in range(1, terms):
            current_term *= (x / i)
            result += current_term

        for _ in range(halvings):
            result *= result

        return result

    @staticmethod
    def _taylor_cos(x, terms=20):
        # Taylor series: cos(x) = 1 - x^2/2! + x^4/4! - ...
        # each term is the one before times -x^2 / ((2n+1)(2n+2)).
        # the series gets less accurate further from 0, and cos repeats every 2 pi, so x is
        # taken mod 2 pi first. 20 terms are accurate to about 1e-15 on [0, pi] and about
        # 2e-14 on [0, 2 pi]
        x %= 2 * PI
        result = 0.0
        term = 1.0
        for n in range(terms):
            result += term
            term *= -x * x / ((2 * n + 1) * (2 * n + 2))
        return result

    def exp(self):
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self._taylor_exp(self.data[i])
            
        out = tensor(out_data, shape=self.shape, children=(self,), op='exp')

        def _backward():
            for i in range(len(self.data)):
                self.grad[i] += out.data[i] * out.grad[i]
                
        out._backward = _backward
        return out


    @staticmethod
    def _parse_input(data):
        if not isinstance(data, (list, tuple)):
            return [data], ()
            
        if not data:
            return [], (0,)
            
        if isinstance(data[0], (list, tuple)):
            flat_list = []
            inner_shape = None
            
            for sub_list in data:
                sub_flat, sub_shape = tensor._parse_input(sub_list)
                
                if inner_shape is None:
                    inner_shape = sub_shape
                elif inner_shape != sub_shape:
                    raise ValueError(f"Irregular tensor shape! Expected {inner_shape}, got {sub_shape}")
                    
                flat_list.extend(sub_flat)
                
            return flat_list, (len(data),) + inner_shape
            
        else:
            if any(isinstance(v, (list, tuple)) for v in data):
                raise ValueError("Irregular tensor shape! Got a list next to a number")
            return list(data), (len(data),)



    def __repr__(self):
        return f"tensor(data={self.data}, shape={self.shape})"



    def __add__(self, other):
        if isinstance(other, (int, float)):
            other = tensor([other] * len(self.data), shape=self.shape)
        if isinstance(other, tensor) and self.shape != other.shape:
            shape = self._broadcast_shape(self.shape, other.shape)
            return self.expand(shape) + other.expand(shape)

        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.shape} + {other.shape}")

        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self.data[i] + other.data[i]
    
        out = tensor(out_data, shape=self.shape, children=(self, other), op="+")
        
        def _backward():
            for i in range(len(self.data)):
                self.grad[i] += 1.0 * out.grad[i]
                other.grad[i] += 1.0 * out.grad[i]
                
        out._backward = _backward
        return out


    def __mul__(self, other):
        if isinstance(other, (int,float)):
            other = tensor([other] * len(self.data),shape=self.shape)
        if isinstance(other, tensor) and self.shape != other.shape:
            shape = self._broadcast_shape(self.shape, other.shape)
            return self.expand(shape) * other.expand(shape)

        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch: {self.shape} * {other.shape}")
        
        out_data = [0.0] * len(self.data) 
        for i in range(len(self.data)):
            out_data[i] = self.data[i] * other.data[i]
        out = tensor(out_data, shape=self.shape, children=(self, other), op="*")

        def _backward():
            for i in range(len(self.data)):
                self.grad[i] += other.data[i] * out.grad[i]
                other.grad[i] += self.data[i] * out.grad[i]
        
        out._backward = _backward
        return out
    
    def matmul(self, other):
        if len(self.shape) < 2 or len(other.shape) < 2:
            raise ValueError("matmul requires atleast 2D tensors")
        
        M, N = self.shape[-2], self.shape[-1]
        N2, P = other.shape[-2], other.shape[-1]

        if N != N2:
            raise ValueError(f"Incompatible shapes for matmul: {self.shape} and {other.shape}")
        
        batch_shape = self.shape[:-2]
        if batch_shape != other.shape[:-2]:
            raise ValueError(f"Batch shapes must match. Got {batch_shape} and {other.shape[:-2]}")

        
        batches = 1
        for dim in batch_shape:
            batches *= dim
            
        
        out_shape = batch_shape + (M, P)
        out_data = [0.0] * (batches * M * P)

        
        stride_A_row, stride_A_col = self.strides[-2], self.strides[-1]
        stride_B_row, stride_B_col = other.strides[-2], other.strides[-1]

        
        matrix_size_A = M * N
        matrix_size_B = N * P
        matrix_size_out = M * P

       
        for b in range(batches):
            
            offset_A = b * matrix_size_A
            offset_B = b * matrix_size_B
            offset_out = b * matrix_size_out

            
            for i in range(M):          
                for j in range(P):      
                    dot_sum = 0.0
                    for k in range(N):  
                        
                        a_val = self.data[offset_A + (i * stride_A_row) + (k * stride_A_col)]
                        b_val = other.data[offset_B + (k * stride_B_row) + (j * stride_B_col)]
                        
                        dot_sum += a_val * b_val
                        
                    out_data[offset_out + (i * P) + j] = dot_sum
                    
        out = tensor(out_data, shape=out_shape, children=(self, other), op="@")
        
        
        def _backward():
            for b in range(batches):
                offset_A = b * matrix_size_A
                offset_B = b * matrix_size_B
                offset_out = b * matrix_size_out

                for i in range(M):          
                    for j in range(P):      
                        
                        grad_out = out.grad[offset_out + (i * P) + j]
                        
                        for k in range(N):  
                            
                            idx_A = offset_A + (i * stride_A_row) + (k * stride_A_col)
                            idx_B = offset_B + (k * stride_B_row) + (j * stride_B_col)
                            
                            
                            self.grad[idx_A] += grad_out * other.data[idx_B]
                            
                            other.grad[idx_B] += self.data[idx_A] * grad_out
            
        out._backward = _backward
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    def conv2d(self, w, stride=1, padding=0):
        # self is a batch of images (N, C, H, W) and w holds O filters (O, C, KH, KW).
        # each filter slides over the image, stride pixels at a time, and at every stop
        # takes the dot product with the patch of the image under it:
        #   out[n, o, i, j] = sum over c, a, b of x[n, c, i*stride + a - padding, j*stride + b - padding] * w[o, c, a, b]
        # padding puts a border of zeros around the image, so the filter can also stop at
        # the edges. output size: (H + 2*padding - KH) // stride + 1, and the same for W.
        # backward: each product x * w in that sum sends g * w to x and g * x to w, where
        # g is the output's grad. a filter is used at every stop, so its grads add up
        if len(self.shape) != 4 or len(w.shape) != 4:
            raise ValueError(f"conv2d needs (N, C, H, W) images and (O, C, KH, KW) filters, got {self.shape} and {w.shape}")
        N, C, H, W = self.shape
        O, C2, KH, KW = w.shape
        if C != C2:
            raise ValueError(f"Images have {C} channels but filters expect {C2}")
        for name, value, low in (("stride", stride, 1), ("padding", padding, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an int >= {low}, got {value}")
        OH = (H + 2 * padding - KH) // stride + 1
        OW = (W + 2 * padding - KW) // stride + 1
        if OH < 1 or OW < 1:
            raise ValueError(f"Filter {KH}x{KW} doesn't fit in a {H}x{W} image with padding {padding}")

        # taps[i * OW + j] lists the products in output pixel (i, j) as pairs of
        # (position in one image, position in one filter). it is the same for every image
        # and filter, so it is built once. taps that land in the zero border are left
        # out, since they would only add 0
        taps = []
        for i in range(OH):
            for j in range(OW):
                pixel = []
                for c in range(C):
                    for a in range(KH):
                        y = i * stride + a - padding
                        if not 0 <= y < H:
                            continue
                        for b in range(KW):
                            x = j * stride + b - padding
                            if 0 <= x < W:
                                pixel.append(((c * H + y) * W + x, (c * KH + a) * KW + b))
                taps.append(pixel)

        image_size, filter_size = C * H * W, C * KH * KW
        out_data = [0.0] * (N * O * OH * OW)
        k = 0
        for n in range(N):
            x0 = n * image_size
            for o in range(O):
                w0 = o * filter_size
                for pixel in taps:
                    total = 0.0
                    for xi, wi in pixel:
                        total += self.data[x0 + xi] * w.data[w0 + wi]
                    out_data[k] = total
                    k += 1

        out = tensor(out_data, shape=(N, O, OH, OW), children=(self, w), op='conv2d')

        def _backward():
            k = 0
            for n in range(N):
                x0 = n * image_size
                for o in range(O):
                    w0 = o * filter_size
                    for pixel in taps:
                        g = out.grad[k]
                        k += 1
                        for xi, wi in pixel:
                            self.grad[x0 + xi] += g * w.data[w0 + wi]
                            w.grad[w0 + wi] += g * self.data[x0 + xi]

        out._backward = _backward
        return out

    def max_pool2d(self, kernel_size, stride=None):
        # cuts each channel of (N, C, H, W) images into kernel_size x kernel_size windows,
        # stride pixels apart, and keeps the largest value in each. stride defaults to
        # kernel_size, so the windows sit side by side and a 2x2 pool halves H and W.
        # output size: (H - kernel_size) // stride + 1, and the same for W.
        # like max, only the largest value in a window decides the output, so backward sends
        # each grad to that one position (the first one on ties). when windows overlap, a
        # value can win more than one and gets the grads of all of them
        if len(self.shape) != 4:
            raise ValueError(f"max_pool2d needs (N, C, H, W) images, got shape {self.shape}")
        if stride is None:
            stride = kernel_size
        for name, value in (("kernel_size", kernel_size), ("stride", stride)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value}")
        N, C, H, W = self.shape
        K = kernel_size
        OH = (H - K) // stride + 1
        OW = (W - K) // stride + 1
        if OH < 1 or OW < 1:
            raise ValueError(f"Window {K}x{K} doesn't fit in a {H}x{W} image")

        # positions[k] is where in self.data output value k was copied from
        positions = []
        for nc in range(N * C):
            base = nc * H * W
            for i in range(OH):
                for j in range(OW):
                    corner = base + i * stride * W + j * stride
                    best = corner
                    for a in range(K):
                        for b in range(K):
                            p = corner + a * W + b
                            if self.data[p] > self.data[best]:
                                best = p
                    positions.append(best)

        out = tensor([self.data[p] for p in positions], shape=(N, C, OH, OW), children=(self,), op='max_pool2d')

        def _backward():
            for k, p in enumerate(positions):
                self.grad[p] += out.grad[k]

        out._backward = _backward
        return out

    def avg_pool2d(self, kernel_size, stride=None):
        # like max_pool2d, but each window gives the mean of its values instead of the largest:
        #   out[n, c, i, j] = sum over a, b of x[n, c, i*stride + a, j*stride + b] / kernel_size^2
        # stride defaults to kernel_size, and the output size is the same as max_pool2d's.
        # every value in a window counts the same, so backward gives each of them
        # g / kernel_size^2. when windows overlap, a value gets a share from each window it's in
        if len(self.shape) != 4:
            raise ValueError(f"avg_pool2d needs (N, C, H, W) images, got shape {self.shape}")
        if stride is None:
            stride = kernel_size
        for name, value in (("kernel_size", kernel_size), ("stride", stride)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an int >= 1, got {value}")
        N, C, H, W = self.shape
        K = kernel_size
        OH = (H - K) // stride + 1
        OW = (W - K) // stride + 1
        if OH < 1 or OW < 1:
            raise ValueError(f"Window {K}x{K} doesn't fit in a {H}x{W} image")

        # windows[k] lists the positions in self.data that output value k averages
        offsets = [a * W + b for a in range(K) for b in range(K)]
        windows = []
        for nc in range(N * C):
            base = nc * H * W
            for i in range(OH):
                for j in range(OW):
                    corner = base + i * stride * W + j * stride
                    windows.append([corner + d for d in offsets])

        scale = 1.0 / (K * K)
        out_data = [sum(self.data[p] for p in window) * scale for window in windows]
        out = tensor(out_data, shape=(N, C, OH, OW), children=(self,), op='avg_pool2d')

        def _backward():
            for k, window in enumerate(windows):
                g = out.grad[k] * scale
                for p in window:
                    self.grad[p] += g

        out._backward = _backward
        return out

    def flatten(self, start_dim=0):
        # joins every dim from start_dim on into one: an (N, C, H, W) batch of images
        # becomes (N, C * H * W) with flatten(1), ready for a linear layer.
        # it is a reshape, so the values keep their order
        n = len(self.shape)
        if n == 0:
            return self.reshape(1)
        if not -n <= start_dim < n:
            raise IndexError(f"start_dim {start_dim} out of range for shape {self.shape}")
        start_dim %= n
        size = 1
        for d in self.shape[start_dim:]:
            size *= d
        return self.reshape(self.shape[:start_dim] + (size,))

    def squeeze(self, axis=None):
        # drops dims of size 1: all of them, or only the ones in axis (an int or a tuple).
        # as in pytorch, a dim in axis that isn't size 1 stays. it is a reshape, so the
        # values keep their order
        n = len(self.shape)
        if axis is None:
            axes = range(n)
        else:
            axes = axis if isinstance(axis, (tuple, list)) else (axis,)
            for d in axes:
                if not -n <= d < n:
                    raise IndexError(f"Dim {d} out of range for shape {self.shape}")
            axes = [d % n for d in axes]
        drop = {d for d in axes if self.shape[d] == 1}
        return self.reshape(tuple(size for d, size in enumerate(self.shape) if d not in drop))

    def unsqueeze(self, axis):
        # puts a new dim of size 1 at axis, so (3, 4).unsqueeze(0) is (1, 3, 4) and
        # unsqueeze(-1) is (3, 4, 1). a negative axis counts from the end of the new shape
        n = len(self.shape)
        if not -n - 1 <= axis <= n:
            raise IndexError(f"Dim {axis} out of range for a new dim in shape {self.shape}")
        axis %= n + 1
        return self.reshape(self.shape[:axis] + (1,) + self.shape[axis:])

    def backward(self):
        # iterative post-order walk, so deep graphs don't hit python's recursion limit
        topo = []
        visited = set()
        stack = [(self, False)]
        while stack:
            node, children_done = stack.pop()
            if children_done:
                topo.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                for child in node._prev:
                    if child not in visited:
                        stack.append((child, False))
        self.grad = [1.0] * len(self.data)
        for node in reversed(topo):
            node._backward()
    
    def _compute_strides(self, shape):
        strides = [0] * len(shape)
        current_stride = 1
        
        for i in reversed(range(len(shape))):
            strides[i] = current_stride
            current_stride *= shape[i]
            
        return tuple(strides)
        
    def get_element(self, *indices):
        if len(indices) != len(self.shape) or any(not 0 <= i < d for i, d in zip(indices, self.shape)):
            raise IndexError(f"Index {indices} out of range for shape {self.shape}")
        flat_index = sum(i * s for i, s in zip(indices, self.strides))
        return self.data[flat_index]

    def reshape(self, *shape):
        # data is stored flat, so reshaping only changes the shape and the values keep
        # their order. backward is the same: each grad goes straight back to its position.
        # accepts x.reshape(2, 3) or x.reshape((2, 3)); one dim can be -1 and is inferred
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if shape.count(-1) > 1 or any(d < -1 for d in shape):
            raise ValueError(f"Invalid shape {shape}")

        known = 1
        for d in shape:
            if d != -1:
                known *= d
        if -1 in shape:
            if known == 0 or len(self.data) % known != 0:
                raise ValueError(f"Cannot reshape {self.shape} ({len(self.data)} values) to {shape}")
            shape = tuple(len(self.data) // known if d == -1 else d for d in shape)
        elif known != len(self.data):
            raise ValueError(f"Cannot reshape {self.shape} ({len(self.data)} values) to {shape}")

        out = tensor(self.data, shape=shape, children=(self,), op='reshape')

        def _backward():
            for i in range(len(self.data)):
                self.grad[i] += out.grad[i]

        out._backward = _backward
        return out

    def transpose(self, dim0=-2, dim1=-1):
        # swaps two dims; the default swaps the last two, so a matrix becomes its transpose.
        # the values are written out again in the new order, so the output is a plain
        # tensor like any other. each output value is copied from one input position,
        # so backward sends each grad straight back to the position it came from.
        n = len(self.shape)
        for d in (dim0, dim1):
            if not -n <= d < n:
                raise IndexError(f"Dim {d} out of range for shape {self.shape}")
        dim0, dim1 = dim0 % n, dim1 % n

        shape = list(self.shape)
        shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        shape = tuple(shape)
        out_strides = self._compute_strides(shape)

        # src[i] is the position in self.data that output position i copies from
        src = []
        for i in range(len(self.data)):
            index = [(i // s) % d for s, d in zip(out_strides, shape)]
            index[dim0], index[dim1] = index[dim1], index[dim0]
            src.append(sum(k * s for k, s in zip(index, self.strides)))

        out = tensor([self.data[j] for j in src], shape=shape, children=(self,), op='transpose')

        def _backward():
            for i, j in enumerate(src):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def permute(self, *dims):
        # puts all dims in a new order at once: output dim k is input dim dims[k], so
        # (B, T, H, d).permute(0, 2, 1, 3) gives (B, H, T, d). accepts x.permute(1, 0) or
        # x.permute((1, 0)). like transpose, the values are written out in the new order
        # and backward sends each grad straight back to the position it came from.
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        n = len(self.shape)
        if len(dims) != n:
            raise ValueError(f"permute needs {n} dims for shape {self.shape}, got {dims}")
        for d in dims:
            if not -n <= d < n:
                raise IndexError(f"Dim {d} out of range for shape {self.shape}")
        dims = tuple(d % n for d in dims)
        if len(set(dims)) != n:
            raise ValueError(f"Dims {dims} repeat a dim")

        shape = tuple(self.shape[d] for d in dims)
        out_strides = self._compute_strides(shape)
        # one step along output dim k is one step along input dim dims[k]
        steps = [self.strides[d] for d in dims]
        src = [sum((i // s) % size * t for s, size, t in zip(out_strides, shape, steps))
               for i in range(len(self.data))]

        out = tensor([self.data[j] for j in src], shape=shape, children=(self,), op='permute')

        def _backward():
            for i, j in enumerate(src):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def __getitem__(self, key):
        # one entry per dim, starting from the left; dims without an entry are kept whole.
        #   an int picks one position and drops that dim:   x[1], x[-1], x[0, 2]
        #   a slice keeps a range:                            x[1:3], x[:, ::2]
        #   a list of ints picks those positions in order:    x[[2, 0, 0]]
        # every output value is copied from one input position, so backward adds each
        # grad back to where it came from (more than once if a list repeats a position)
        if not isinstance(key, tuple):
            key = (key,)
        if len(key) > len(self.shape):
            raise IndexError(f"Too many indices {key} for shape {self.shape}")

        def position(i, size):
            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError(f"Indices must be ints, slices or lists of ints, got {i!r}")
            if not -size <= i < size:
                raise IndexError(f"Index {i} out of range for size {size}")
            return i % size

        shape = []
        src = [0]
        for dim, size in enumerate(self.shape):
            k = key[dim] if dim < len(key) else slice(None)
            if isinstance(k, slice):
                picks = list(range(*k.indices(size)))
                shape.append(len(picks))
            elif isinstance(k, list):
                picks = [position(i, size) for i in k]
                shape.append(len(picks))
            else:
                picks = [position(k, size)]
            src = [j + p * self.strides[dim] for j in src for p in picks]

        out = tensor([self.data[j] for j in src], shape=shape, children=(self,), op='getitem')

        def _backward():
            for i, j in enumerate(src):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def split(self, split_size, axis=0):
        # cuts x into pieces along an axis and returns them as a tuple. an int gives pieces
        # of that size, the last one smaller if it doesn't divide the axis; a list gives the
        # size of each piece, and they must add up to the axis. each piece is a slice
        # x[:, a:b], so its values and grads come from __getitem__, and concat(pieces, axis)
        # gives x back
        n = len(self.shape)
        if not -n <= axis < n:
            raise IndexError(f"Axis {axis} out of range for shape {self.shape}")
        axis %= n
        size = self.shape[axis]
        if isinstance(split_size, (tuple, list)):
            sizes = list(split_size)
            if any(s < 0 for s in sizes) or sum(sizes) != size:
                raise ValueError(f"split sizes {split_size} must be >= 0 and add up to {size}")
        else:
            if split_size < 1:
                raise ValueError(f"split size must be at least 1, got {split_size}")
            sizes = [min(split_size, size - a) for a in range(0, size, split_size)]

        pieces, start = [], 0
        for s in sizes:
            pieces.append(self[(slice(None),) * axis + (slice(start, start + s),)])
            start += s
        return tuple(pieces)

    def chunk(self, chunks, axis=0):
        # splits into at most `chunks` pieces: each has ceil(size / chunks) values along
        # the axis and the last one gets what's left, as in pytorch. so 6 values in 3 chunks
        # are pieces of 2, and 6 values in 4 chunks are 3 pieces of 2
        if chunks < 1:
            raise ValueError(f"chunks must be at least 1, got {chunks}")
        return self.split(-(-self.shape[axis] // chunks), axis)

    def _positions_along(self, axis, index, op):
        # for gather and scatter_add: index has as many dims as x, the same size as x in
        # every dim but axis, and holds positions 0..size-1 along axis. returns index as a
        # tensor and, for each of its values, the position in x it points to
        if not isinstance(index, tensor):
            index = tensor(index)
        outer, size, inner, _ = self._reduce_layout(axis, keepdim=True)
        axis = axis % len(self.shape)
        if len(index.shape) != len(self.shape) or any(
                d != axis and index.shape[d] != self.shape[d] for d in range(len(self.shape))):
            raise ValueError(f"{op} needs an index shaped like {self.shape} in every dim but {axis}, got {index.shape}")

        # index is laid out as [outer][picks][inner], x as [outer][size][inner]
        picks = index.shape[axis]
        positions = []
        for i, k in enumerate(index.data):
            if isinstance(k, bool) or not (isinstance(k, int) or (isinstance(k, float) and k.is_integer())):
                raise TypeError(f"{op} needs whole-number positions, got {k!r}")
            if not 0 <= k < size:
                raise IndexError(f"{op} position {k} out of range for size {size}")
            o, r = i // (picks * inner), i % inner
            positions.append((o * size + int(k)) * inner + r)
        return index, positions

    def gather(self, axis, index):
        # picks values along one axis by position, a separate choice at every spot of the
        # other axes. index has as many dims as x, the same size as x in every dim but axis,
        # and holds positions 0..size-1 along axis. for a 2-d x:
        #   axis=1: out[i][j] = x[i][index[i][j]]
        #   axis=0: out[i][j] = x[index[i][j]][j]
        # the output has index's shape. with log probabilities (B, C) and labels as a (B, 1)
        # index, it picks each row's log probability of its label. indexing with lists picks
        # the same positions for every row; gather lets each row pick its own.
        # every output value is a copy of one input value, so backward adds each grad back to
        # where it came from, twice if a position was picked twice. index gets no grad
        index, src = self._positions_along(axis, index, 'gather')
        out = tensor([self.data[j] for j in src], shape=index.shape, children=(self,), op='gather')

        def _backward():
            for i, j in enumerate(src):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def scatter_add(self, axis, index, src):
        # gather run backwards: adds each value of src into a copy of x, at the position
        # index gives it along an axis. for a 2-d x:
        #   axis=1: out[i][index[i][j]] += src[i][j]
        #   axis=0: out[index[i][j]][j] += src[i][j]
        # values sent to the same spot all add in. index and src have the same shape, which
        # is x's in every dim but axis. x's grad passes straight through, and each src
        # value's grad is out's grad where it was added, which is a gather. an embedding's
        # backward is this: each row of the table gets the grads of every place its id was
        # used. index gets no grad
        index, dst = self._positions_along(axis, index, 'scatter_add')
        if src.shape != index.shape:
            raise ValueError(f"scatter_add needs src shaped like the index {index.shape}, got {src.shape}")
        out_data = list(self.data)
        for i, j in enumerate(dst):
            out_data[j] += src.data[i]
        out = tensor(out_data, shape=self.shape, children=(self, src), op='scatter_add')

        def _backward():
            for i in range(len(self.data)):
                self.grad[i] += out.grad[i]
            for i, j in enumerate(dst):
                src.grad[i] += out.grad[j]

        out._backward = _backward
        return out

    def topk(self, k, axis=-1, largest=True):
        # the k largest values along an axis, biggest first, and where they were.
        # returns (values, indices), both shaped like x with axis cut down to k.
        # largest=False gives the k smallest, smallest first. on ties the lower index
        # comes first, like max and argmax.
        # finding the order is plain sorting; picking the values is gather, so backward is
        # gather's: each value's grad goes back to the input it came from and the inputs
        # that weren't picked get 0. indices get no grad, like argmax
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"topk needs an int k, got {k!r}")
        outer, size, inner, _ = self._reduce_layout(axis, keepdim=True)
        axis = axis % len(self.shape)
        if not 1 <= k <= size:
            raise ValueError(f"topk needs 1 <= k <= {size}, got {k}")

        # indices laid out as [outer][k][inner]. python's sort is stable, also with
        # reverse=True, so equal values keep their order
        indices = [0] * (outer * k * inner)
        for o in range(outer):
            for r in range(inner):
                column = [self.data[(o * size + j) * inner + r] for j in range(size)]
                order = sorted(range(size), key=lambda j: column[j], reverse=largest)
                for t in range(k):
                    indices[(o * k + t) * inner + r] = order[t]

        shape = self.shape[:axis] + (k,) + self.shape[axis + 1:]
        indices = tensor(indices, shape=shape)
        return self.gather(axis, indices), indices

    def sort(self, axis=-1, descending=False):
        # sorts the values along an axis, smallest first, or biggest first with
        # descending=True, and returns (values, indices) like topk, which this is with k as
        # the whole axis. equal values keep their order (a stable sort). values come from
        # gather, so each one's grad goes back to where it came from; indices get no grad
        return self.topk(self.shape[axis], axis, largest=descending)

    def argsort(self, axis=-1, descending=False):
        # the positions that would sort x along an axis: x.gather(axis, x.argsort(axis))
        # is x sorted
        return self.sort(axis, descending)[1]

    @staticmethod
    def _broadcast_shape(a, b):
        # line the shapes up from the right. in each position the sizes must match or one
        # of them must be 1, and a missing dim counts as 1. (3, 1) and (4,) give (3, 4)
        n = max(len(a), len(b))
        a = (1,) * (n - len(a)) + tuple(a)
        b = (1,) * (n - len(b)) + tuple(b)
        shape = []
        for da, db in zip(a, b):
            if da != db and da != 1 and db != 1:
                raise ValueError(f"Shapes {a} and {b} can't be broadcast together")
            shape.append(db if da == 1 else da)
        return tuple(shape)

    def expand(self, target_shape):
        # repeats values along dims of size 1, and adds new dims on the left, until the
        # tensor has target_shape. many output positions copy the same input value, so
        # backward adds all their grads back into that one value.
        target_shape = tuple(target_shape)
        if self.shape == target_shape:
            return self
        if self.shape == (1,) and target_shape == ():
            return self.reshape(())
        extra = len(target_shape) - len(self.shape)
        if extra < 0 or any(d != 1 and d != t for d, t in zip(self.shape, target_shape[extra:])):
            raise ValueError(f"Cannot broadcast {self.shape} to {target_shape}")

        # an output index moves through self.data with self's stride, or not at all
        # along a dim that self repeats (size 1) or doesn't have (the new dims on the left)
        strides = [0] * extra + [0 if d == 1 else s for d, s in zip(self.shape, self.strides)]
        src = [0]
        for size, stride in zip(target_shape, strides):
            src = [j + k * stride for j in src for k in range(size)]

        out = tensor([self.data[j] for j in src], shape=target_shape, children=(self,), op='expand')

        def _backward():
            for i, j in enumerate(src):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def repeat(self, *sizes):
        # tiles x: sizes[k] copies along dim k, so [1, 2].repeat(3) is [1, 2, 1, 2, 1, 2] and
        # a (2, 3) matrix .repeat(2, 1) is (4, 3), the matrix stacked on itself. extra sizes
        # add new dims on the left, as in pytorch, so [1, 2].repeat(2, 1) is [[1, 2], [1, 2]].
        # unlike expand, it copies dims of any size. output index k along a dim of size n
        # copies index k mod n, so backward adds the grads of all the copies into one value
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
            sizes = tuple(sizes[0])
        extra = len(sizes) - len(self.shape)
        if extra < 0 or any(r < 0 for r in sizes):
            raise ValueError(f"repeat needs at least {len(self.shape)} sizes, all >= 0, for shape {self.shape}, got {sizes}")
        shape = (1,) * extra + self.shape
        strides = (0,) * extra + self.strides
        src = [0]
        for n, stride, r in zip(shape, strides, sizes):
            src = [j + (k % n) * stride for j in src for k in range(n * r)]

        out_shape = tuple(n * r for n, r in zip(shape, sizes))
        out = tensor([self.data[j] for j in src], shape=out_shape, children=(self,), op='repeat')

        def _backward():
            for i, j in enumerate(src):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def pad(self, widths, value=0.0):
        # puts a border of value around the tensor. widths has one (before, after) pair for
        # each of the last len(widths) dims, so for images (N, C, H, W)
        # x.pad([(1, 1), (2, 2)]) adds a row above and below and two columns on each side,
        # (N, C, H + 2, W + 4). the dims in front are left alone.
        # every value of self lands at one spot of the output, its index moved on by the
        # befores, so backward hands it the grad at that spot. the border is made of
        # constants and sends nothing back
        widths = [tuple(w) for w in widths]
        if len(widths) > len(self.shape):
            raise ValueError(f"pad got {len(widths)} pairs of widths for a tensor with {len(self.shape)} dims")
        for w in widths:
            if len(w) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in w):
                raise ValueError(f"pad widths must be (before, after) pairs of ints >= 0, got {w!r}")
        widths = [(0, 0)] * (len(self.shape) - len(widths)) + widths
        out_shape = tuple(d + b + a for d, (b, a) in zip(self.shape, widths))
        out_strides = self._compute_strides(out_shape)

        # where each value of self goes, in self's order: index k along a dim of self is
        # index k + before along the same dim of the output
        dst = [0]
        for size, (before, _), stride in zip(self.shape, widths, out_strides):
            dst = [j + (k + before) * stride for j in dst for k in range(size)]

        size = 1
        for d in out_shape:
            size *= d
        out_data = [float(value)] * size
        for i, j in enumerate(dst):
            out_data[j] = self.data[i]
        out = tensor(out_data, shape=out_shape, children=(self,), op='pad')

        def _backward():
            for i, j in enumerate(dst):
                self.grad[i] += out.grad[j]

        out._backward = _backward
        return out

    def roll(self, shift, axis=None):
        # moves the values shift places along an axis, and the ones pushed off the end come
        # back in at the start: [1, 2, 3, 4].roll(1) is [4, 1, 2, 3]. a negative shift goes
        # the other way. axis=None rolls all the values as one long row and keeps the shape.
        # value k along the axis goes to (k + shift) mod n, so every value lands at exactly
        # one spot, and backward gives it the grad from there (rolling the grad back by -shift)
        if isinstance(shift, bool) or not isinstance(shift, int):
            raise ValueError(f"roll shift must be an int, got {shift!r}")
        if axis is None:
            n = len(self.data)
            dst = [(k + shift) % n for k in range(n)] if n else []
        else:
            if isinstance(axis, bool) or not isinstance(axis, int) or not -len(self.shape) <= axis < len(self.shape):
                raise ValueError(f"roll axis must be an int in [{-len(self.shape)}, {len(self.shape)}), got {axis!r}")
            axis %= len(self.shape)
            n, stride = self.shape[axis], self.strides[axis]
            # flat index i is k = (i // stride) % n along the axis; moving to k' changes it
            # by (k' - k) * stride
            dst = []
            for i in range(len(self.data)):
                k = (i // stride) % n
                dst.append(i + ((k + shift) % n - k) * stride)

        out_data = [0.0] * len(self.data)
        for i, j in enumerate(dst):
            out_data[j] = self.data[i]
        out = tensor(out_data, shape=self.shape, children=(self,), op='roll')

        def _backward():
            for i, j in enumerate(dst):
                self.grad[i] += out.grad[j]

        out._backward = _backward
        return out

    def flip(self, *dims):
        # reverses the order of the values along each dim given: [1, 2, 3].flip(0) is
        # [3, 2, 1], and flipping both dims of a matrix turns it half a turn. accepts
        # x.flip(0, 1) or x.flip((0, 1)). index k along a flipped dim of size n comes from
        # n - 1 - k, so every value moves to one spot and backward sends its grad back
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        n = len(self.shape)
        for d in dims:
            if not -n <= d < n:
                raise IndexError(f"Dim {d} out of range for shape {self.shape}")
        dims = [d % n for d in dims]
        if len(set(dims)) != len(dims):
            raise ValueError(f"Dims {tuple(dims)} repeat a dim")

        # going from k to n - 1 - k changes the flat index by (n - 1 - 2k) * stride
        src = []
        for i in range(len(self.data)):
            j = i
            for d in dims:
                size, stride = self.shape[d], self.strides[d]
                j += (size - 1 - 2 * ((i // stride) % size)) * stride
            src.append(j)

        out = tensor([self.data[j] for j in src], shape=self.shape, children=(self,), op='flip')

        def _backward():
            for i, j in enumerate(src):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def _triangle(self, k, lower):
        # keeps the values on and below (lower) or on and above (upper) diagonal k of the
        # last two dims, and sets the rest to 0. a value at row i, column j is on diagonal
        # j - i: 0 is the main diagonal, k > 0 is above it, k < 0 below. the dims in front
        # are a batch, each matrix done the same way. the kept values pass their grad back
        # and the zeroed ones send nothing
        if len(self.shape) < 2:
            raise ValueError(f"{'tril' if lower else 'triu'} needs at least 2 dims, got shape {self.shape}")
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError(f"diagonal k must be an int, got {k!r}")
        rows, cols = self.shape[-2:]
        keep = [(j - i <= k) if lower else (j - i >= k) for i in range(rows) for j in range(cols)]
        n = rows * cols
        out = tensor([x if keep[i % n] else 0.0 for i, x in enumerate(self.data)], shape=self.shape,
                     children=(self,), op='tril' if lower else 'triu')

        def _backward():
            for i in range(len(self.data)):
                if keep[i % n]:
                    self.grad[i] += out.grad[i]

        out._backward = _backward
        return out

    def tril(self, k=0):
        # the lower triangle: x[..., i, j] for j <= i + k, else 0. ones(T, T).tril() is
        # the causal mask, a 1 wherever position i may look at position j
        return self._triangle(k, True)

    def triu(self, k=0):
        # the upper triangle: x[..., i, j] for j >= i + k, else 0
        return self._triangle(k, False)

    def relu(self):
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            # If negative make 0, else no change
            out_data[i] = 0.0 if self.data[i] < 0 else self.data[i]
        
        out = tensor(out_data, shape=self.shape, children=(self,), op="relu")
        def _backward():
            for i in range(len(self.data)):
                local_grad = 1.0 if out.data[i] > 0 else 0.0
                
                self.grad[i] += local_grad * out.grad[i]

        out._backward = _backward
        return out

    def abs(self):
        # |x|, with slope -1 left of 0 and 1 right of it. at 0 there is no single slope and
        # the grad is 0, as in pytorch
        out = tensor([abs(x) for x in self.data], shape=self.shape, children=(self,), op='abs')

        def _backward():
            for i, x in enumerate(self.data):
                if x != 0:
                    self.grad[i] += (1.0 if x > 0 else -1.0) * out.grad[i]

        out._backward = _backward
        return out
    
    def __neg__(self): 
        return self * -1.0

    def __sub__(self, other): 
        return self + (-other)

    def __radd__(self, other): 
        return self + other

    def __rsub__(self, other): 
        return other + (-self)

    def __rmul__(self, other): 
        return self * other
    
    def __pow__(self, other):
        if not isinstance(other, (int, float)):
            raise ValueError("Only supporting int/float powers for now")
        if not float(other).is_integer() and any(v < 0 for v in self.data):
            raise ValueError(f"Negative base with power {other} gives a complex number")
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self.data[i] ** other
        out = tensor(out_data, shape=self.shape, children=(self,), op=f'**{other}')

        def _backward():
            for i in range(len(self.data)):
                local_grad = other * (self.data[i] ** (other - 1))
                self.grad[i] += local_grad * out.grad[i]

        out._backward = _backward
        return out
    
    def __truediv__(self, other): 
        return self * (other ** -1)

    def __rtruediv__(self, other): 
        return other * (self ** -1)
    

    @staticmethod
    def _taylor_log(x, terms=30):
        if x <= 0:
            raise ValueError(f"log is undefined for {x}")
        if x == float('inf'):
            return x

        # the series converges fast only near 1, so scale x into [0.5, 2]
        # and add back k * log(2)
        k = 0
        while x > 2.0:
            x /= 2.0
            k += 1
        while x < 0.5:
            x *= 2.0
            k -= 1

        z = (x - 1.0) / (x + 1.0)
        z_squared = z * z
        numerator = z
        result = 0.0

        for i in range(1, terms * 2, 2):
            result += numerator / i
            numerator *= z_squared

        return 2.0 * result + k * 0.6931471805599453

    def log(self):
        
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self._taylor_log(self.data[i] + 1e-8)
            
        out = tensor(out_data, shape=self.shape, children=(self,), op='log')

        def _backward():
            for i in range(len(self.data)):
                local_grad = 1.0 / (self.data[i] + 1e-8)
                self.grad[i] += local_grad * out.grad[i]
                
        out._backward = _backward
        return out
    
    # both helpers only ever call exp on a non-positive number, so nothing overflows
    @staticmethod
    def _sigmoid(x):
        if x >= 0:
            return 1.0 / (1.0 + tensor._taylor_exp(-x))
        e = tensor._taylor_exp(x)
        return e / (1.0 + e)

    @staticmethod
    def _tanh(x):
        e = tensor._taylor_exp(-2.0 * abs(x))
        t = (1.0 - e) / (1.0 + e)
        return t if x >= 0 else -t

    def sigmoid(self):
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self._sigmoid(self.data[i])

        out = tensor(out_data, shape=self.shape, children=(self,), op='sigmoid')

        def _backward():
            for i in range(len(self.data)):
                s = out.data[i]
                self.grad[i] += s * (1.0 - s) * out.grad[i]

        out._backward = _backward
        return out

    def tanh(self):
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self._tanh(self.data[i])

        out = tensor(out_data, shape=self.shape, children=(self,), op='tanh')

        def _backward():
            for i in range(len(self.data)):
                local_grad = 1.0 - (out.data[i] ** 2)
                self.grad[i] += local_grad * out.grad[i]
                
        out._backward = _backward
        return out
    

    def cos(self):
        # cos of every value, from the Taylor series in _taylor_cos.
        # d/dx cos(x) = -sin(x), so backward gives each value -sin(x) times the output's grad
        out = tensor([self._taylor_cos(v) for v in self.data], shape=self.shape, children=(self,), op='cos')

        def _backward():
            for i, v in enumerate(self.data):
                self.grad[i] -= self._taylor_cos(v - PI / 2) * out.grad[i]

        out._backward = _backward
        return out

    def sin(self):
        # sin(x) = cos(x - pi/2): the same wave moved a quarter turn.
        # d/dx sin(x) = cos(x), so backward gives each value cos(x) times the output's grad
        out = tensor([self._taylor_cos(v - PI / 2) for v in self.data], shape=self.shape, children=(self,), op='sin')

        def _backward():
            for i, v in enumerate(self.data):
                self.grad[i] += self._taylor_cos(v) * out.grad[i]

        out._backward = _backward
        return out

    def leaky_relu(self, alpha=0.01):
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self.data[i] if self.data[i] > 0 else (alpha * self.data[i])
        
        out = tensor(out_data, shape=self.shape, children=(self,), op="leaky_relu")
        def _backward():
            for i in range(len(self.data)):
                local_grad = 1.0 if self.data[i] > 0 else alpha
                self.grad[i] += local_grad * out.grad[i]
        out._backward = _backward
        return out

    def elu(self, alpha=1.0):
        # x above 0, and alpha * (exp(x) - 1) below, which flattens out at -alpha instead of
        # stopping at 0 like relu (Clevert et al., 2015). negative values keep a small slope,
        # alpha * exp(x), which is out + alpha. with alpha = 1 both sides have slope 1 at 0,
        # so there is no corner. 0 itself counts as the negative side, as in pytorch
        out_data = [x if x > 0 else alpha * (self._taylor_exp(x) - 1.0) for x in self.data]
        out = tensor(out_data, shape=self.shape, children=(self,), op='elu')

        def _backward():
            for i, x in enumerate(self.data):
                slope = 1.0 if x > 0 else out.data[i] + alpha
                self.grad[i] += slope * out.grad[i]

        out._backward = _backward
        return out

    def _reduce_layout(self, axis, keepdim):
        # for reducing over one axis: flat data is laid out as [outer][size][inner], where
        # size is the axis being reduced. position (o, k, r) is at (o * size + k) * inner + r,
        # and reducing over k leaves [outer][inner]. also returns the output shape
        n = len(self.shape)
        if not -n <= axis < n:
            raise IndexError(f"Axis {axis} out of range for shape {self.shape}")
        axis = axis % n
        outer = 1
        for d in self.shape[:axis]:
            outer *= d
        inner = 1
        for d in self.shape[axis + 1:]:
            inner *= d
        if keepdim:
            shape = self.shape[:axis] + (1,) + self.shape[axis + 1:]
        else:
            shape = self.shape[:axis] + self.shape[axis + 1:]
        return outer, self.shape[axis], inner, shape

    def sum(self, axis=None, keepdim=False):
        # axis=None adds up everything. with an axis, values that differ only along that
        # axis are added together, so that dim disappears (or stays as size 1 with keepdim).
        # every input value adds into one output value with weight 1, so backward copies
        # each output grad back to all the inputs that went into it.
        if axis is None:
            total = sum(self.data)
            shape = (1,) * len(self.shape) if keepdim else ()
            out = tensor([total], shape=shape, children=(self,), op='sum')

            def _backward():
                for i in range(len(self.data)):
                    self.grad[i] += out.grad[0]

            out._backward = _backward
            return out

        outer, size, inner, shape = self._reduce_layout(axis, keepdim)

        # dst[i] is the output position that input position i adds into
        dst = [o * inner + r for o in range(outer) for k in range(size) for r in range(inner)]
        out_data = [0.0] * (outer * inner)
        for i, j in enumerate(dst):
            out_data[j] += self.data[i]

        out = tensor(out_data, shape=shape, children=(self,), op='sum')

        def _backward():
            for i, j in enumerate(dst):
                self.grad[i] += out.grad[j]

        out._backward = _backward
        return out
    
    def cumsum(self, axis):
        # running total along one axis: out[k] = x[0] + x[1] + ... + x[k] at every position
        # of the other axes. the shape stays the same, and the last value along the axis is
        # the sum. x[j] is added into every out[k] with k >= j, so backward is a running
        # total too, taken from the other end: x[j] gets out.grad[j] + out.grad[j+1] + ...
        outer, size, inner, _ = self._reduce_layout(axis, keepdim=True)
        out_data = [0.0] * len(self.data)
        for o in range(outer):
            for r in range(inner):
                total = 0.0
                for k in range(size):
                    i = (o * size + k) * inner + r
                    total += self.data[i]
                    out_data[i] = total

        out = tensor(out_data, shape=self.shape, children=(self,), op='cumsum')

        def _backward():
            for o in range(outer):
                for r in range(inner):
                    total = 0.0
                    for k in reversed(range(size)):
                        i = (o * size + k) * inner + r
                        total += out.grad[i]
                        self.grad[i] += total

        out._backward = _backward
        return out

    def prod(self, axis=None, keepdim=False):
        # multiplies the values together, over everything with axis=None or along one axis.
        # d out / d x_i is the product of all the other values. dividing out by x_i would give
        # that, but not when x_i is 0, so backward builds it from two running products
        # instead: before[k] = x_0 * ... * x_(k-1) and after[k] = x_(k+1) * ... * x_(n-1).
        # one zero then gives every other position a grad of 0 and the zero's own position
        # the product of the rest; two zeros give 0 everywhere
        if axis is None:
            outer, size, inner = 1, len(self.data), 1
            shape = (1,) * len(self.shape) if keepdim else ()
        else:
            outer, size, inner, shape = self._reduce_layout(axis, keepdim)

        # groups[j] lists the input positions that go into output value j, in order along the axis
        groups = [[(o * size + k) * inner + r for k in range(size)] for o in range(outer) for r in range(inner)]
        out_data = []
        for group in groups:
            total = 1.0
            for i in group:
                total *= self.data[i]
            out_data.append(total)

        out = tensor(out_data, shape=shape, children=(self,), op='prod')

        def _backward():
            for j, group in enumerate(groups):
                before = 1.0
                after = [1.0] * len(group)
                for k in reversed(range(len(group) - 1)):
                    after[k] = after[k + 1] * self.data[group[k + 1]]
                for k, i in enumerate(group):
                    self.grad[i] += out.grad[j] * before * after[k]
                    before *= self.data[i]

        out._backward = _backward
        return out

    def cumprod(self, axis):
        # running product along one axis: out[k] = x[0] * x[1] * ... * x[k] at every position
        # of the other axes. the shape stays the same, and the last value along the axis is
        # the prod. x[j] is in every out[k] with k >= j, and there its grad is the product of
        # the others: x[0] * ... * x[j-1], which is out[j-1], times x[j+1] * ... * x[k].
        # so x[j] gets out[j-1] * rest[j], where rest[j] adds up the second part over k:
        # rest[j] = out.grad[j] + x[j+1] * out.grad[j+1] + x[j+1] * x[j+2] * out.grad[j+2] + ...
        #         = out.grad[j] + x[j+1] * rest[j+1]
        # which is one pass from the other end. nothing is divided, so zeros are fine
        outer, size, inner, _ = self._reduce_layout(axis, keepdim=True)
        out_data = [0.0] * len(self.data)
        for o in range(outer):
            for r in range(inner):
                total = 1.0
                for k in range(size):
                    i = (o * size + k) * inner + r
                    total *= self.data[i]
                    out_data[i] = total

        out = tensor(out_data, shape=self.shape, children=(self,), op='cumprod')

        def _backward():
            for o in range(outer):
                for r in range(inner):
                    rest = 0.0
                    for k in reversed(range(size)):
                        i = (o * size + k) * inner + r
                        # one step along the axis is inner positions in the flat data
                        if k < size - 1:
                            rest *= self.data[i + inner]
                        rest += out.grad[i]
                        before = out.data[i - inner] if k > 0 else 1.0
                        self.grad[i] += before * rest

        out._backward = _backward
        return out

    def logsumexp(self, axis=None, keepdim=False):
        # log(sum of exp(x)) over one axis, or over everything with axis=None. exp(1000) is
        # already too big for a float, so first take out the largest value m:
        #   logsumexp(x) = m + log(sum over k of exp(x_k - m))
        # then no exp is bigger than 1, and the largest is exactly 1, so the sum is at least 1
        # and its log can't be -inf either. it's a smooth max: it lies between max(x) and
        # max(x) + log(n), closer to max(x) the more the largest value stands out.
        # d out / d x_i = exp(x_i) / sum over k of exp(x_k) = exp(x_i - out), which is the
        # softmax, so backward gives x_i the output's grad times softmax_i.
        # log_softmax(x) is x - logsumexp(x) over the last axis. if the largest value is
        # infinite (like a row of all -inf from a mask), the answer is that value, and the
        # row gets no grad
        if axis is None:
            outer, size, inner = 1, len(self.data), 1
            shape = (1,) * len(self.shape) if keepdim else ()
        else:
            outer, size, inner, shape = self._reduce_layout(axis, keepdim)
        if size == 0:
            raise ValueError(f"Cannot take logsumexp over an empty axis of shape {self.shape}")

        # groups[j] lists the input positions that go into output value j
        groups = [[(o * size + k) * inner + r for k in range(size)] for o in range(outer) for r in range(inner)]
        out_data = []
        for group in groups:
            m = max(self.data[i] for i in group)
            if m in (float('inf'), float('-inf')):
                out_data.append(m)
                continue
            total = sum(self._taylor_exp(self.data[i] - m) for i in group)
            out_data.append(m + self._taylor_log(total))

        out = tensor(out_data, shape=shape, children=(self,), op='logsumexp')

        def _backward():
            for j, group in enumerate(groups):
                if out.data[j] in (float('inf'), float('-inf')):
                    continue
                for i in group:
                    self.grad[i] += out.grad[j] * self._taylor_exp(self.data[i] - out.data[j])

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdim=False):
        # sum divided by how many values went into each sum. built from sum and *, so
        # backward comes for free: each input gets out.grad / count
        if axis is None:
            count = len(self.data)
        else:
            if not -len(self.shape) <= axis < len(self.shape):
                raise IndexError(f"Axis {axis} out of range for shape {self.shape}")
            count = self.shape[axis]
        return self.sum(axis, keepdim) * (1.0 / count)
    
    def var(self, axis=None, keepdim=False):
        # mean of the squared distance from the mean (divides by n, not n - 1).
        # the mean keeps its dim so it broadcasts back against self
        m = self.mean(axis, keepdim=True)
        return ((self - m) ** 2).mean(axis, keepdim)
    
    def std(self):
        # own op so a constant tensor gets gradient 0 (std is at its minimum there)
        # instead of hitting 0 ** -0.5 in pow's backward
        n = len(self.data)
        m = sum(self.data) / n
        s = (sum((v - m) ** 2 for v in self.data) / n) ** 0.5
        out = tensor([s], shape=(), children=(self,), op='std')

        def _backward():
            if s == 0.0:
                return
            for i in range(n):
                self.grad[i] += (self.data[i] - m) / (n * s) * out.grad[0]

        out._backward = _backward
        return out
    
    def norm(self, axis=None, keepdim=False):
        # the length of a vector, sqrt(x_0^2 + x_1^2 + ...), over everything with axis=None
        # or along one axis. d out / d x_i = x_i / out, the vector scaled to length 1. its own
        # op, like std, because a vector of zeros would hit 0 ** -0.5 in pow's backward: the
        # length is at its minimum there, so it gets a grad of 0
        if axis is None:
            outer, size, inner = 1, len(self.data), 1
            shape = (1,) * len(self.shape) if keepdim else ()
        else:
            outer, size, inner, shape = self._reduce_layout(axis, keepdim)

        # groups[j] lists the input positions that go into output value j
        groups = [[(o * size + k) * inner + r for k in range(size)] for o in range(outer) for r in range(inner)]
        out_data = [sum(self.data[i] ** 2 for i in group) ** 0.5 for group in groups]
        out = tensor(out_data, shape=shape, children=(self,), op='norm')

        def _backward():
            for j, group in enumerate(groups):
                if out.data[j] == 0.0:
                    continue
                for i in group:
                    self.grad[i] += self.data[i] / out.data[j] * out.grad[j]

        out._backward = _backward
        return out

    def _max_positions(self, axis, keepdim):
        # for each output value: the flat position of the largest input along the axis,
        # and its index along that axis. on ties the first one wins.
        # axis=None looks at everything, so the index is a position in the flat data
        if axis is None:
            outer, size, inner = 1, len(self.data), 1
            shape = (1,) * len(self.shape) if keepdim else ()
        else:
            outer, size, inner, shape = self._reduce_layout(axis, keepdim)
        if size == 0:
            raise ValueError(f"Cannot take the max over an empty axis of shape {self.shape}")

        positions, indices = [], []
        for o in range(outer):
            for r in range(inner):
                best = 0
                for k in range(1, size):
                    if self.data[(o * size + k) * inner + r] > self.data[(o * size + best) * inner + r]:
                        best = k
                positions.append((o * size + best) * inner + r)
                indices.append(best)
        return positions, indices, shape

    def max(self, axis=None, keepdim=False):
        # only the largest input decides the output, so backward sends each grad
        # to that one position and the other inputs get 0
        positions, _, shape = self._max_positions(axis, keepdim)
        out = tensor([self.data[j] for j in positions], shape=shape, children=(self,), op='max')

        def _backward():
            for i, j in enumerate(positions):
                self.grad[j] += out.grad[i]

        out._backward = _backward
        return out

    def argmax(self, axis=None, keepdim=False):
        # where the max is, as integer indices. not part of the graph: an index
        # doesn't change smoothly with the input, so it has no gradient
        _, indices, shape = self._max_positions(axis, keepdim)
        return tensor(indices, shape=shape)

    def min(self, axis=None, keepdim=False):
        # the smallest value is the largest one after flipping signs: min(x) = -max(-x).
        # so this reuses max's forward and backward, the grad goes only to the smallest
        # input, and on ties the first one wins
        return -(-self).max(axis, keepdim)

    def argmin(self, axis=None, keepdim=False):
        return (-self).argmax(axis, keepdim)

    def maximum(self, other):
        # the bigger of two values at every position, where max looks for the biggest value
        # inside one tensor. other can be a number or broadcast against x like +. the bigger
        # side decides the output, so it gets the grad and the smaller side gets nothing. on
        # a tie each side gets half, as in pytorch
        if isinstance(other, (int, float)):
            other = tensor([other] * len(self.data), shape=self.shape)
        shape = self._broadcast_shape(self.shape, other.shape)
        a, b = self.expand(shape), other.expand(shape)

        out = tensor([x if x > y else y for x, y in zip(a.data, b.data)], shape=shape,
                     children=(a, b), op='maximum')

        def _backward():
            for i, (x, y) in enumerate(zip(a.data, b.data)):
                share = 1.0 if x > y else 0.5 if x == y else 0.0
                a.grad[i] += share * out.grad[i]
                b.grad[i] += (1.0 - share) * out.grad[i]

        out._backward = _backward
        return out

    def minimum(self, other):
        # the smaller of two values: min(x, y) = -max(-x, -y), the same flip min uses
        return -(-self).maximum(-other)

    def clamp(self, min=None, max=None):
        # limits every value to [min, max]. either bound can be None for no limit, so
        # clamp(min=0) is relu. inside the range the output is x, slope 1; where a bound
        # takes over the output is that constant, slope 0. a value exactly on a bound
        # counts as inside and keeps its grad, as in pytorch
        lo, hi = min, max
        if lo is None and hi is None:
            raise ValueError("clamp needs a min, a max or both")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"clamp min {lo} is bigger than max {hi}")
        out_data = [0.0] * len(self.data)
        for i, x in enumerate(self.data):
            if lo is not None and x < lo:
                x = lo
            if hi is not None and x > hi:
                x = hi
            out_data[i] = x

        out = tensor(out_data, shape=self.shape, children=(self,), op='clamp')

        def _backward():
            for i, x in enumerate(self.data):
                if (lo is None or x >= lo) and (hi is None or x <= hi):
                    self.grad[i] += out.grad[i]

        out._backward = _backward
        return out

    def softmax(self):
        # over the last dimension, so each row of a (B, C) batch sums to 1
        C = self.shape[-1] if self.shape else 1
        out_data = [0.0] * len(self.data)
        for start in range(0, len(self.data), C):
            row = self.data[start:start + C]
            max_val = max(row)
            exp_vals = [self._taylor_exp(v - max_val) for v in row]
            sum_exp = sum(exp_vals)
            for j in range(C):
                out_data[start + j] = exp_vals[j] / sum_exp

        out = tensor(out_data, shape=self.shape, children=(self,), op='softmax')

        def _backward():
            for start in range(0, len(self.data), C):
                dot = 0.0
                for j in range(C):
                    dot += out.data[start + j] * out.grad[start + j]
                for j in range(C):
                    s = out.data[start + j]
                    self.grad[start + j] += s * (out.grad[start + j] - dot)

        out._backward = _backward
        return out
    
    def log_softmax(self):
        # log of softmax over the last dim, without taking the log of a tiny softmax value:
        # log_softmax(x)_j = x_j - max - log(sum_k exp(x_k - max)).
        # d out_j / d x_i = [i == j] - softmax_i, so the grad for x_i in a row is
        # g_i - softmax_i * (sum of g over the row)
        C = self.shape[-1] if self.shape else 1
        out_data = [0.0] * len(self.data)
        softmax_vals = [0.0] * len(self.data)
        for start in range(0, len(self.data), C):
            row = self.data[start:start + C]
            max_val = max(row)
            exp_vals = [self._taylor_exp(v - max_val) for v in row]
            sum_exp = sum(exp_vals)
            log_sum_exp = self._taylor_log(sum_exp)
            for j in range(C):
                out_data[start + j] = row[j] - max_val - log_sum_exp
                softmax_vals[start + j] = exp_vals[j] / sum_exp

        out = tensor(out_data, shape=self.shape, children=(self,), op='log_softmax')

        def _backward():
            for start in range(0, len(self.data), C):
                total = sum(out.grad[start:start + C])
                for j in range(C):
                    self.grad[start + j] += out.grad[start + j] - softmax_vals[start + j] * total

        out._backward = _backward
        return out

    def layer_norm(self, eps=1e-5):
        # moves each row (the last dim) to mean 0 and variance 1:
        #   x_hat = (x - mean) / sqrt(var + eps)
        # eps keeps it finite when every value in a row is the same.
        # moving x_i changes x_hat_i directly, but also shifts the row's mean (which moves
        # every x_hat) and its variance (which rescales every x_hat). adding the three up gives
        #   dL/dx_i = (g_i - mean(g) - x_hat_i * mean(g * x_hat)) / sqrt(var + eps)
        # where g = dL/dx_hat and both means are over the row
        C = self.shape[-1] if self.shape else 1
        out_data = [0.0] * len(self.data)
        inv_stds = []
        for start in range(0, len(self.data), C):
            row = self.data[start:start + C]
            mean = sum(row) / C
            var = sum((v - mean) ** 2 for v in row) / C
            inv_std = (var + eps) ** -0.5
            inv_stds.append(inv_std)
            for j in range(C):
                out_data[start + j] = (row[j] - mean) * inv_std

        out = tensor(out_data, shape=self.shape, children=(self,), op='layer_norm')

        def _backward():
            for r, start in enumerate(range(0, len(self.data), C)):
                g = out.grad[start:start + C]
                x_hat = out.data[start:start + C]
                mean_g = sum(g) / C
                mean_g_x_hat = sum(a * b for a, b in zip(g, x_hat)) / C
                for j in range(C):
                    self.grad[start + j] += (g[j] - mean_g - x_hat[j] * mean_g_x_hat) * inv_stds[r]

        out._backward = _backward
        return out

    def rms_norm(self, eps=1e-5):
        # like layer_norm without subtracting the mean: divides each row (the last dim) by
        # its root mean square, so the squares of the outputs average to about 1:
        #   x_hat = x / sqrt(mean(x^2) + eps)
        # it skips a pass over the row, and LLaMA and other newer language models use it
        # in place of layer_norm. eps keeps an all-zero row at 0 instead of 0 / 0.
        # with r = 1 / sqrt(mean(x^2) + eps), moving x_i changes x_hat_i directly and
        # rescales the whole row through r, which gives
        #   dL/dx_i = r * (g_i - x_hat_i * mean(g * x_hat))
        # where g = dL/dx_hat. it's layer_norm's formula without the mean(g) term
        C = self.shape[-1] if self.shape else 1
        out_data = [0.0] * len(self.data)
        inv_rms = []
        for start in range(0, len(self.data), C):
            row = self.data[start:start + C]
            r = (sum(v * v for v in row) / C + eps) ** -0.5
            inv_rms.append(r)
            for j in range(C):
                out_data[start + j] = row[j] * r

        out = tensor(out_data, shape=self.shape, children=(self,), op='rms_norm')

        def _backward():
            for n, start in enumerate(range(0, len(self.data), C)):
                g = out.grad[start:start + C]
                x_hat = out.data[start:start + C]
                mean_g_x_hat = sum(a * b for a, b in zip(g, x_hat)) / C
                for j in range(C):
                    self.grad[start + j] += (g[j] - x_hat[j] * mean_g_x_hat) * inv_rms[n]

        out._backward = _backward
        return out

    def mse_loss(self, target):
        if self.shape != target.shape:
            raise ValueError(f"Shape mismatch in mse_loss: {self.shape} vs {target.shape}")
        
        diff_data = [self.data[i] - target.data[i] for i in range(len(self.data))]
        squared = [d * d for d in diff_data]
        loss_val = sum(squared) / len(self.data)
        
        out = tensor([loss_val], shape=(), children=(self, target), op='mse_loss')
        
        def _backward():
            scale = 2.0 / len(self.data)
            for i in range(len(self.data)):
                grad_contrib = scale * (self.data[i] - target.data[i]) * out.grad[0]
                self.grad[i] += grad_contrib
        
        out._backward = _backward
        return out

    def l1_loss(self, target):
        # the mean absolute error, mean(|self - target|). every value pushes with a grad of
        # the same size, 1 / n, however far off it is, so outliers count for less than with
        # mse_loss, but the steps don't shrink near the target (huber_loss mixes the two).
        # built from abs and mean, so the grads come from them, and unlike mse_loss the
        # target gets a grad too, the opposite of self's
        if self.shape != target.shape:
            raise ValueError(f"Shape mismatch in l1_loss: {self.shape} vs {target.shape}")
        return (self - target).abs().mean()
    
    def huber_loss(self, target, delta=1.0):
        # squared error for small errors, absolute error for big ones (Huber, 1964). with
        # d = self - target for each value:
        #   loss(d) = d^2 / 2                   if |d| <= delta
        #             delta * (|d| - delta / 2)  otherwise
        # averaged over all values. the two pieces meet at |d| = delta with the same value
        # and slope, so the loss is smooth. its grad per value is d clipped to [-delta, delta],
        # divided by the number of values. with mse the grad grows with the error, so a few
        # far-off values (outliers, bad labels) can take over the whole step; here each value
        # pushes with at most delta. near 0 it acts like mse, so the steps still shrink as the
        # error does, which absolute error alone wouldn't do.
        # a delta bigger than every error gives mse_loss / 2. pytorch's smooth_l1_loss(beta)
        # is huber_loss(delta=beta) / beta. like mse_loss, the target gets no grad
        if self.shape != target.shape:
            raise ValueError(f"Shape mismatch in huber_loss: {self.shape} vs {target.shape}")
        if isinstance(delta, bool) or not delta > 0:
            raise ValueError(f"delta must be > 0, got {delta!r}")
        n = len(self.data)
        diffs = [a - b for a, b in zip(self.data, target.data)]
        total = 0.0
        for d in diffs:
            total += d * d / 2 if abs(d) <= delta else delta * (abs(d) - delta / 2)
        out = tensor([total / n], shape=(), children=(self, target), op='huber_loss')

        def _backward():
            g = out.grad[0] / n
            for i, d in enumerate(diffs):
                self.grad[i] += g * max(-delta, min(delta, d))

        out._backward = _backward
        return out

    def cross_entropy_loss(self, target):
        if self.shape != target.shape:
            raise ValueError(f"Shape mismatch in cross_entropy_loss: {self.shape} vs {target.shape}")
        
        # softmax over the last dimension, loss averaged over rows.
        # each target row should be one-hot or sum to 1
        C = self.shape[-1] if self.shape else 1
        rows = len(self.data) // C
        softmax_vals = [0.0] * len(self.data)

        loss_val = 0.0
        for start in range(0, len(self.data), C):
            row = self.data[start:start + C]
            max_val = max(row)
            exp_vals = [self._taylor_exp(v - max_val) for v in row]
            sum_exp = sum(exp_vals)
            log_sum_exp = self._taylor_log(sum_exp)
            for j in range(C):
                softmax_vals[start + j] = exp_vals[j] / sum_exp
                # log softmax = x - max - log(sum(exp(x - max)))
                loss_val -= target.data[start + j] * (row[j] - max_val - log_sum_exp)
        loss_val /= rows

        out = tensor([loss_val], shape=(), children=(self, target), op='cross_entropy')

        def _backward():
            for i in range(len(self.data)):
                grad_contrib = (softmax_vals[i] - target.data[i]) / rows * out.grad[0]
                self.grad[i] += grad_contrib
        
        out._backward = _backward
        return out
    
    def kl_div(self, target):
        # Kullback-Leibler divergence KL(p || q): how far the model's distribution q is from a
        # target distribution p. self holds log q, one row per example (usually from
        # log_softmax), and target holds p, probabilities that add up to 1 in each row:
        #   loss = (1/rows) * sum over rows and classes of p * (log p - log q)
        # it's 0 when q = p and positive otherwise. it equals cross entropy against p minus
        # the entropy of p, and the entropy doesn't depend on the model, so the grad is the
        # same as cross entropy's, -p/rows for each log q, but the loss reaches 0 at the best
        # fit. it isn't symmetric: KL(p || q) and KL(q || p) differ.
        # a class with p = 0 adds 0 (p log p goes to 0 as p does), even where log q is -inf.
        # the target gets no grad. used for distillation (Hinton et al., 2015), where a small
        # model learns to match a bigger one's whole output distribution instead of only the labels
        if self.shape != target.shape:
            raise ValueError(f"Shape mismatch in kl_div: {self.shape} vs {target.shape}")
        C = self.shape[-1] if self.shape else 1
        rows = len(self.data) // C
        for start in range(0, len(target.data), C):
            row = target.data[start:start + C]
            if min(row) < 0 or abs(sum(row) - 1) > 1e-6:
                raise ValueError(f"kl_div needs target rows of probabilities that add up to 1, got {row}")

        total = 0.0
        for lq, p in zip(self.data, target.data):
            if p > 0:
                total += p * (self._taylor_log(p) - lq)
        out = tensor([total / rows], shape=(), children=(self, target), op='kl_div')

        def _backward():
            for i, p in enumerate(target.data):
                self.grad[i] -= p * out.grad[0] / rows

        out._backward = _backward
        return out

    def binary_cross_entropy_with_logits(self, target):
        # for yes/no outputs: self holds raw scores (logits), target holds 0 or 1 (or a
        # probability) for each one, and the sigmoid happens inside. per value,
        #   -t * log(sigmoid(x)) - (1 - t) * log(1 - sigmoid(x))  =  max(x, 0) - x * t + log(1 + exp(-|x|))
        # the right side never takes the log of a tiny number, so large |x| stays finite.
        # averaged over all values; d loss / d x = (sigmoid(x) - t) / n
        if self.shape != target.shape:
            raise ValueError(f"Shape mismatch in binary_cross_entropy_with_logits: {self.shape} vs {target.shape}")
        n = len(self.data)
        loss_val = 0.0
        for x, t in zip(self.data, target.data):
            loss_val += max(x, 0.0) - x * t + self._taylor_log(1.0 + self._taylor_exp(-abs(x)))
        loss_val /= n

        out = tensor([loss_val], shape=(), children=(self, target), op='bce_with_logits')

        def _backward():
            for i in range(n):
                self.grad[i] += (self._sigmoid(self.data[i]) - target.data[i]) / n * out.grad[0]

        out._backward = _backward
        return out

    def nll_loss(self, labels, label_smoothing=0.0):
        # negative log likelihood: self holds log probabilities, one row per example
        # (usually from log_softmax), and labels holds the right class for each row as
        # an int. loss = -(1/rows) * sum over rows of self[row, label].
        # only the picked values affect the loss, and each one gets grad -1/rows.
        # with one-hot targets the loss only reaches 0 at probability 1, so training keeps
        # pushing the right class's score up and the model gets overconfident.
        # label_smoothing = e moves e of the target onto all C classes evenly, so the target
        # is 1 - e + e/C for the right class and e/C for each of the others:
        #   loss = -(1/rows) * sum over rows of ((1 - e) * self[row, label] + (e/C) * sum over j of self[row, j])
        # that's cross entropy against the smoothed target, which is lowest when the model
        # predicts exactly that target, and then it equals the target's entropy, not 0
        # (Szegedy et al., 2016). each value gets grad -(e/C)/rows, and the picked ones
        # another -(1 - e)/rows. the original transformer used e = 0.1, which made its
        # perplexity worse but its translations better
        if isinstance(label_smoothing, bool) or not 0 <= label_smoothing <= 1:
            raise ValueError(f"label_smoothing must be in [0, 1], got {label_smoothing!r}")
        e = label_smoothing
        C = self.shape[-1] if self.shape else 1
        rows = len(self.data) // C
        labels = labels.data if isinstance(labels, tensor) else list(labels)
        if len(labels) != rows:
            raise ValueError(f"Got {len(labels)} labels for {rows} rows")
        picked = []
        for r, label in enumerate(labels):
            if isinstance(label, bool) or not float(label).is_integer() or not 0 <= label < C:
                raise ValueError(f"Label {label!r} is not a class index in 0..{C - 1}")
            picked.append(r * C + int(label))

        # a class the model gives probability 0 has log probability -inf. that's fine where
        # the target is 0 too, but 0 * -inf is nan, so a term with weight 0 is skipped
        total = 0.0
        if e < 1:
            total += (1 - e) * sum(self.data[i] for i in picked)
        if e > 0:
            total += e / C * sum(self.data)
        out = tensor([-total / rows], shape=(), children=(self,), op='nll_loss')

        def _backward():
            g = out.grad[0] / rows
            for i in range(len(self.data)):
                self.grad[i] -= g * e / C
            for i in picked:
                self.grad[i] -= g * (1 - e)

        out._backward = _backward
        return out

    def accuracy(self, labels):
        # fraction of rows whose highest score is at the right class. self holds one row
        # of scores (logits or probabilities) per example, labels holds the right class
        # for each row as an int. a plain number, not a tensor: it has no gradient
        C = self.shape[-1] if self.shape else 1
        rows = len(self.data) // C
        labels = labels.data if isinstance(labels, tensor) else list(labels)
        if len(labels) != rows:
            raise ValueError(f"Got {len(labels)} labels for {rows} rows")
        if rows == 0:
            raise ValueError("accuracy needs at least one row")
        predictions = self.argmax(axis=-1).data if self.shape else [0]
        correct = sum(1 for p, label in zip(predictions, labels) if p == label)
        return correct / rows

    def gelu(self):
        # tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        k = 0.7978845608028654
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            x = self.data[i]
            t = self._tanh(k * (x + 0.044715 * x * x * x))
            out_data[i] = 0.5 * x * (1.0 + t)

        out = tensor(out_data, shape=self.shape, children=(self,), op='gelu')

        def _backward():
            for i in range(len(self.data)):
                x = self.data[i]
                t = self._tanh(k * (x + 0.044715 * x * x * x))
                du_dx = k * (1.0 + 3 * 0.044715 * x * x)
                local_grad = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
                self.grad[i] += local_grad * out.grad[i]

        out._backward = _backward
        return out

    def silu(self):
        # silu(x) = x * sigmoid(x), also called swish. smooth like gelu: about x for big x,
        # about 0 for very negative x, with a small dip below 0 in between.
        # with s = sigmoid(x), the product rule and ds/dx = s * (1 - s) give
        # d/dx = s + x * s * (1 - s) = s * (1 + x * (1 - s))
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            out_data[i] = self.data[i] * self._sigmoid(self.data[i])

        out = tensor(out_data, shape=self.shape, children=(self,), op='silu')

        def _backward():
            for i in range(len(self.data)):
                x = self.data[i]
                s = self._sigmoid(x)
                self.grad[i] += s * (1.0 + x * (1.0 - s)) * out.grad[i]

        out._backward = _backward
        return out

    @staticmethod
    def _log1p(e):
        # log(1 + e) for small e >= 0. 1 + e rounds to a float u, and for e below about 1e-16
        # u is exactly 1, so log(u) would be 0 while the answer is about e. log(u) is exactly
        # right for u, and u - 1 is exactly what got added to 1, so scaling log(u) by
        # e / (u - 1) fixes the rounding (Goldberg, "What every computer scientist should
        # know about floating-point arithmetic", 1991)
        u = 1.0 + e
        if u == 1.0:
            return e
        return tensor._taylor_log(u) * e / (u - 1.0)

    def softplus(self):
        # softplus(x) = log(1 + exp(x)), a smooth relu: about 0 for very negative x, about x
        # for big x, and log(2) at 0. it's always above relu, by at most log(2).
        # exp(1000) is too big for a float, so it's worked out as
        #   max(x, 0) + log(1 + exp(-|x|))
        # where the exp is at most 1. d/dx = exp(x) / (1 + exp(x)) = sigmoid(x), so the slope
        # goes smoothly from 0 to 1 where relu's jumps
        out_data = [0.0] * len(self.data)
        for i in range(len(self.data)):
            x = self.data[i]
            out_data[i] = max(x, 0.0) + self._log1p(self._taylor_exp(-abs(x)))

        out = tensor(out_data, shape=self.shape, children=(self,), op='softplus')

        def _backward():
            for i in range(len(self.data)):
                self.grad[i] += self._sigmoid(self.data[i]) * out.grad[i]

        out._backward = _backward
        return out


def concat(tensors, axis=0):
    # joins tensors along one axis; every other dim must match. inside each [outer] block
    # the output holds the first tensor's values along the axis, then the second's, and so on.
    # each output value is copied from one input position, so backward hands each grad back
    tensors = list(tensors)
    if not tensors:
        raise ValueError("concat needs at least one tensor")
    first = tensors[0]
    outer, _, inner, _ = first._reduce_layout(axis, False)
    axis = axis % len(first.shape)
    for t in tensors:
        if (len(t.shape) != len(first.shape) or t.shape[:axis] != first.shape[:axis]
                or t.shape[axis + 1:] != first.shape[axis + 1:]):
            raise ValueError(f"Cannot concat shapes {first.shape} and {t.shape} along axis {axis}")

    # sources[i] is (which tensor, position in its data) for output position i
    sources = []
    for o in range(outer):
        for n, t in enumerate(tensors):
            block = t.shape[axis] * inner
            for p in range(o * block, (o + 1) * block):
                sources.append((n, p))

    size = sum(t.shape[axis] for t in tensors)
    shape = first.shape[:axis] + (size,) + first.shape[axis + 1:]
    out = tensor([tensors[n].data[p] for n, p in sources], shape=shape, children=tensors, op='concat')

    def _backward():
        for i, (n, p) in enumerate(sources):
            tensors[n].grad[p] += out.grad[i]

    out._backward = _backward
    return out


def stack(tensors, axis=0):
    # joins same-shape tensors along a new axis: stacking n tensors of shape (3, 4) on
    # axis 0 gives (n, 3, 4), and on axis -1 gives (3, 4, n). each tensor gets a size-1
    # dim at that axis with reshape, then concat joins them along it, so forward and
    # backward both come from those two ops
    tensors = list(tensors)
    if not tensors:
        raise ValueError("stack needs at least one tensor")
    shape = tensors[0].shape
    for t in tensors:
        if t.shape != shape:
            raise ValueError(f"stack needs tensors of the same shape, got {shape} and {t.shape}")
    n = len(shape) + 1  # dims in the output
    if not -n <= axis < n:
        raise IndexError(f"Axis {axis} out of range for stacking shape {shape}")
    axis %= n
    return concat([t.reshape(shape[:axis] + (1,) + shape[axis:]) for t in tensors], axis)


def where(condition, a, b):
    # picks each value from a where the condition is true (nonzero) and from b elsewhere:
    #   out_i = a_i if condition_i else b_i
    # all three broadcast against each other like +, and a or b can be a plain number,
    # like where(mask, scores, float("-inf")). each output comes from exactly one of a and
    # b, so backward sends its grad there and the other one gets nothing for that spot.
    # the condition only chooses, so it gets no grad and isn't part of the graph
    if not isinstance(condition, tensor):
        condition = tensor(condition)
    a = a if isinstance(a, tensor) else tensor(float(a))
    b = b if isinstance(b, tensor) else tensor(float(b))
    shape = tensor._broadcast_shape(tensor._broadcast_shape(condition.shape, a.shape), b.shape)
    with no_grad():
        pick = condition.expand(shape).data
    a, b = a.expand(shape), b.expand(shape)

    out = tensor([x if c else y for c, x, y in zip(pick, a.data, b.data)], shape=shape,
                 children=(a, b), op='where')

    def _backward():
        for i, c in enumerate(pick):
            if c:
                a.grad[i] += out.grad[i]
            else:
                b.grad[i] += out.grad[i]

    out._backward = _backward
    return out


def one_hot(ids, num_classes=None):
    # turns class ids into vectors of num_classes values, all 0 except a 1 at the id:
    # one_hot([2, 0], 3) is [[0, 0, 1], [1, 0, 0]]. ids can be a list, nested lists or a
    # tensor of any shape, and the result has shape ids.shape + (num_classes,).
    # num_classes=None uses the largest id + 1. ids are labels, not something to learn,
    # so the result is a constant with no grad going back to them.
    # one_hot(ids, n) @ table picks rows of table, which is what an embedding does without
    # building the vectors, and cross_entropy_loss takes one-hot targets
    ids = ids if isinstance(ids, tensor) else tensor(ids)
    for i in ids.data:
        if isinstance(i, bool) or not float(i).is_integer() or i < 0:
            raise ValueError(f"one_hot ids must be whole numbers >= 0, got {i!r}")
    if num_classes is None:
        if not ids.data:
            raise ValueError("one_hot can't work out num_classes from no ids, pass it")
        num_classes = int(max(ids.data)) + 1
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"num_classes must be an int >= 1, got {num_classes!r}")
    data = [0.0] * (len(ids.data) * num_classes)
    for k, i in enumerate(ids.data):
        if i >= num_classes:
            raise ValueError(f"one_hot id {int(i)} is not below num_classes {num_classes}")
        data[k * num_classes + int(i)] = 1.0
    return tensor(data, shape=ids.shape + (num_classes,))


def cosine_similarity(a, b, axis=-1, eps=1e-8):
    # the cosine of the angle between a and b along an axis: 1 for the same direction,
    # 0 at right angles, -1 for opposite directions, whatever the lengths:
    #   cos = sum(a * b) / max(|a| |b|, eps)
    # a and b broadcast against each other, and the axis disappears from the output.
    # it's built from ops, so backward comes from them. eps keeps a zero vector at 0
    # instead of 0 / 0. the denominator is computed as sqrt(max(|a|^2 |b|^2, eps^2)),
    # so the sqrt never sees 0, whose slope is infinite; where eps takes over, clamp
    # gives the lengths no grad, as max() would
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    a = a if isinstance(a, tensor) else tensor(a)
    b = b if isinstance(b, tensor) else tensor(b)
    shape = tensor._broadcast_shape(a.shape, b.shape)
    a, b = a.expand(shape), b.expand(shape)
    dot = (a * b).sum(axis)
    lengths2 = (a * a).sum(axis) * (b * b).sum(axis)
    return dot / lengths2.clamp(min=eps * eps) ** 0.5


def einsum(equation, *tensors):
    # sums products of values over named dims, one letter per dim:
    #   "ij,jk->ik" matmul         "bij,bjk->bik" batched matmul   "ij->ji" transpose
    #   "i,i->" dot product        "i,j->ij" outer product         "ij->i" row sums
    #   "ii->i" the diagonal       "ii->" the trace
    # the letters after -> are the output dims in that order, and every other letter is
    # summed over. without ->, the output is the letters that appear once, in alphabetical
    # order, as in numpy and pytorch. a letter twice in one operand walks its diagonal.
    # pytorch's ... for "the other dims" isn't supported.
    # each output value is a sum of products, one for each setting of the summed letters,
    # so backward gives each factor out.grad times the product of the other factors
    equation = equation.replace(" ", "")
    lhs, arrow, rhs = equation.partition("->")
    inputs = lhs.split(",")
    if len(inputs) != len(tensors):
        raise ValueError(f"einsum {equation!r} has {len(inputs)} operands, got {len(tensors)} tensors")
    sizes = {}
    for letters, t in zip(inputs, tensors):
        if not all(c.isalpha() for c in letters) or len(letters) != len(t.shape):
            raise ValueError(f"einsum operand {letters!r} doesn't fit shape {t.shape}")
        for c, n in zip(letters, t.shape):
            if sizes.setdefault(c, n) != n:
                raise ValueError(f"einsum letter {c!r} has sizes {sizes[c]} and {n}")
    if arrow:
        if not all(c in sizes for c in rhs) or len(set(rhs)) != len(rhs):
            raise ValueError(f"einsum output {rhs!r} must use input letters, each at most once")
        out_letters = rhs
    else:
        out_letters = "".join(sorted(c for c in sizes if lhs.count(c) == 1))
    summed = [c for c in sizes if c not in out_letters]

    # walk every setting of the letters, output letters first, keeping each tensor's
    # position. a letter's step in a tensor is the sum of the strides of its dims with
    # that letter, so a letter used twice moves along the diagonal
    pos = [[0] * len(tensors)]
    for c in list(out_letters) + summed:
        steps = [sum(s for d, s in zip(letters, t.strides) if d == c) for letters, t in zip(inputs, tensors)]
        pos = [[p + k * s for p, s in zip(ps, steps)] for ps in pos for k in range(sizes[c])]
    # settings are in order, so setting i adds to output value i // per_out
    per_out = 1
    for c in summed:
        per_out *= sizes[c]
    out_shape = tuple(sizes[c] for c in out_letters)
    n_out = 1
    for n in out_shape:
        n_out *= n
    out_data = [0.0] * n_out
    for i, ps in enumerate(pos):
        v = 1.0
        for t, p in zip(tensors, ps):
            v *= t.data[p]
        out_data[i // per_out] += v

    out = tensor(out_data, shape=out_shape, children=tensors, op='einsum')

    def _backward():
        for i, ps in enumerate(pos):
            g = out.grad[i // per_out]
            for a, (t, p) in enumerate(zip(tensors, ps)):
                rest = g
                for b, (u, q) in enumerate(zip(tensors, ps)):
                    if b != a:
                        rest *= u.data[q]
                t.grad[p] += rest

    out._backward = _backward
    return out


class no_grad:
    # runs ops without recording the graph:
    #   with no_grad():
    #       scores = model(x)
    # the graph is only needed for backward(). evaluating a model or generating text only
    # reads .data, and the graph would keep every tensor made along the way alive until
    # the result is dropped. results made inside are constants: if a later graph uses one,
    # backward() treats it as plain data and sends no grads past it.
    # model.eval() is a separate switch that changes what dropout and batch norm do, so
    # evaluation usually wants both
    def __enter__(self):
        global _grad_enabled
        self.was_enabled = _grad_enabled
        _grad_enabled = False

    def __exit__(self, *exc):
        # runs even when the block raises. restoring the old setting instead of turning
        # recording back on keeps nested no_grad() blocks working
        global _grad_enabled
        _grad_enabled = self.was_enabled


def gradcheck(f, *inputs, eps=1e-6, atol=1e-5, rtol=1e-4):
    # checks backward() against central finite differences: nudge each input value
    # up and down by eps and measure how much the output moves, (f(x+eps) - f(x-eps)) / 2eps.
    # f must return a single value, like a loss. returns True or raises at the first mismatch
    for x in inputs:
        x.grad = [0.0] * len(x.data)
    out = f(*inputs)
    if len(out.data) != 1:
        raise ValueError(f"gradcheck needs f to return a single value, got shape {out.shape}")
    out.backward()

    for n, x in enumerate(inputs):
        for i in range(len(x.data)):
            old = x.data[i]
            # these runs only read the output, so they don't need a graph
            with no_grad():
                x.data[i] = old + eps
                up = f(*inputs).data[0]
                x.data[i] = old - eps
                down = f(*inputs).data[0]
            x.data[i] = old

            numeric = (up - down) / (2 * eps)
            analytic = x.grad[i]
            if abs(analytic - numeric) > atol + rtol * abs(numeric):
                raise ValueError(f"Gradient mismatch at input {n}, index {i}: "
                                 f"backward gave {analytic}, finite differences gave {numeric}")
    return True
