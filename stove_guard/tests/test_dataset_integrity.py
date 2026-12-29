from pathlib import Path

import pytest
from PIL import Image

from stove_guard.dataset_integrity import capture_group, nearest_hashes, phash, source_family


def test_originals_and_augmentations_keep_the_same_family():
    assert source_family('DSC_123_JPG.rf.abc123') == source_family('DSC_123_JPG.rf.def456')


def test_unresolved_capture_sequences_are_never_split_by_frame_number():
    assert capture_group('DSC_4779_JPG.rf.abc') == capture_group('DSC_9338_JPG.rf.def')
    assert capture_group('Screenshot-from-2022-01-01-10-00.rf.abc') == capture_group('Screenshot-from-2022-01-01-11-00.rf.def')
    assert capture_group('sample1.rf.abc') == capture_group('sample2.rf.def')


def test_nearest_hamming_matches_python_reference():
    reference = [0, 255, (1 << 64)-1, 123456789]
    query = [3, 127, (1 << 63)]
    ds, ns = nearest_hashes(query, reference)
    assert ds == [min((q ^ r).bit_count() for r in reference) for q in query]
    assert all((q ^ reference[n]).bit_count() == d for q,n,d in zip(query,ns,ds))
    assert nearest_hashes([], []) == ([], [])
    with pytest.raises(ValueError):
        nearest_hashes([1], [])


def test_phash_reproducible_on_same_pixels(tmp_path: Path):
    a, b = tmp_path/'a.png', tmp_path/'b.png'
    Image.new('RGB', (80, 64), 'red').save(a)
    b.write_bytes(a.read_bytes())
    assert phash(a) == phash(b)
