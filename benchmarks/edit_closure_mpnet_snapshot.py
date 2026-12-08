"""Keep the original English reader's weights and preprocessing together."""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from .edit_closure_multiwoz_reader import MODEL_REVISION


FILES = {
    'config.json': 'd46a3e04ded82bba22528424480697d394eeda6a27484e08c5bb2bdf5906cfa0',
    'model.safetensors': '78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658',
    'special_tokens_map.json': '9ef40e9c160511bf3f46ceb71f1471dafa1e9473d5120bb816c36b2efa75f8ba',
    'tokenizer.json': 'b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842',
    'tokenizer_config.json': '67f2ff7e223518e729869bb3a70f0caf8368fe549383fc11cfe2dfb42fffc268',
    'vocab.txt': 'dbd90cb94e2247bd4d4ccaecbf616d2290e66691d7d5e5bb81f063c2d0649ada',
}


@contextmanager
def verified_snapshot(root):
    root = Path(root)
    if root.name != MODEL_REVISION:
        raise ValueError('Use the frozen original MPNet revision directory')
    verified = {}
    for name, expected in FILES.items():
        asset = root/name
        if not asset.is_file():
            raise ValueError(f'Missing original MPNet file: {name}')
        with asset.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Original MPNet file changed: {name}')
        verified[name] = asset.resolve(strict=True)

    # AutoModel and AutoTokenizer discover optional sidecars by filename.
    # Expose the verified inputs and keep unrelated files out of that lookup.
    with TemporaryDirectory(prefix='editclosure-mpnet-') as directory:
        snapshot = Path(directory)/MODEL_REVISION
        snapshot.mkdir()
        for name, asset in verified.items():
            (snapshot/name).symlink_to(asset)
        yield snapshot
