"""Route cross-CUDA Tensor.to calls through host memory without changing values."""
from collections import Counter


def install(torch):
    original_to = torch.Tensor.to
    original_cuda = torch.Tensor.cuda
    original_copy = torch.Tensor.copy_
    if getattr(original_to, '_memory_boundary_host_bridge', False):
        raise RuntimeError('Host bridge already installed')
    counts = Counter()

    def safe_to(tensor, *args, **kwargs):
        destination = kwargs.get('device')
        if args:
            first = args[0]
            if isinstance(first, torch.Tensor):
                destination = first.device
            elif isinstance(first, (torch.device, str, int)):
                destination = first
        if destination is not None and tensor.device.type == 'cuda':
            if isinstance(destination, int):
                destination = torch.device('cuda', destination)
            else:
                destination = torch.device(destination)
            if destination.type == 'cuda':
                index = destination.index
                if index is None:
                    index = torch.cuda.current_device()
                if index != tensor.device.index:
                    counts[f'{tensor.device.index}->{index}'] += 1
                    counts[f'bytes:{tensor.device.index}->{index}'] += tensor.numel() * tensor.element_size()
                    # cpu() is synchronous by default. Dtype/layout/options are
                    # then handled by the original Tensor.to implementation.
                    host = original_to(tensor, device='cpu', non_blocking=False,
                                       memory_format=torch.preserve_format)
                    result = original_to(host, *args, **kwargs)
                    torch.cuda.synchronize(index)
                    return result
        return original_to(tensor, *args, **kwargs)

    safe_to._memory_boundary_host_bridge = True

    def safe_cuda(tensor, device=None, non_blocking=False, memory_format=torch.preserve_format):
        target = torch.device('cuda', device) if isinstance(device, int) else torch.device(device or 'cuda')
        if tensor.device.type == 'cuda':
            return safe_to(tensor, device=target, non_blocking=non_blocking, memory_format=memory_format)
        return original_cuda(tensor, device=device, non_blocking=non_blocking, memory_format=memory_format)

    def guarded_copy(tensor, source, *args, **kwargs):
        if (isinstance(source, torch.Tensor) and tensor.device.type == source.device.type == 'cuda'
                and tensor.device.index != source.device.index):
            raise RuntimeError('Unvalidated cross-CUDA copy_ operation; stop instead of bypassing host bridge')
        return original_copy(tensor, source, *args, **kwargs)

    torch.Tensor.to = safe_to
    torch.Tensor.cuda = safe_cuda
    torch.Tensor.copy_ = guarded_copy
    return {'counts': counts, 'original_to': original_to}
