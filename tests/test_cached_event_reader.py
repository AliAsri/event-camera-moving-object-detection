"""SYNTHETIC_TEST_ONLY: bounded reader lifetime, worker isolation and parity."""

import json
import multiprocessing
import os
import pickle

import h5py
import numpy as np
import pytest

from pfe_events.io import DsecReaderCache, load_rectify_map, read_dsec_window


def spawned_read(cache, path, queue):
    with cache:
        events = cache.read_window(path, 1_001_000, 1_002_000)
        result = {'pid': cache._pid, 'times': events['t'].tolist(), 'entries': len(cache._events)}
    queue.put({**result, 'closed': cache.closed})


def event_file(path, *, times=(0, 999, 1000, 1000, 1999, 2000, 2999), index=None):
    times = np.asarray(times, dtype=np.int64)
    if index is None:
        duration = int(times[-1]) // 1000 + 2 if len(times) else 1
        index = np.searchsorted(times, np.arange(duration) * 1000)
    with h5py.File(path, 'w') as handle:
        for key, value in {'t': times, 'x': np.arange(len(times), dtype=np.uint16),
                           'y': np.zeros(len(times), dtype=np.uint16),
                           'p': np.arange(len(times), dtype=np.uint8) % 2}.items():
            handle[f'events/{key}'] = value
        handle['t_offset'] = 1_000_000
        handle['ms_to_idx'] = index
    return path


def map_file(path, shape=(4, 8)):
    yy, xx = np.indices(shape)
    mapping = np.stack([xx, yy], axis=-1).astype(np.float32)
    mapping[0, 0] = [np.nan, -1]
    with h5py.File(path, 'w') as handle:
        handle['rectify_map'] = mapping
    return path


@pytest.mark.parametrize('start,end', [
    (0, 1_000_000), (999_000, 1_000_001), (1_001_000, 1_002_000),
    (1_001_000, 1_001_000), (1_002_999, 1_003_000), (0, 2_000_000),
    (1_003_000, 2_000_000), (-2000, -1000),
])
@pytest.mark.parametrize('index', [None, [0, 2]])
def test_cached_and_reopened_windows_identical_at_boundaries(tmp_path, start, end, index):
    path = event_file(tmp_path / 'events.h5', index=index)
    expected = read_dsec_window(path, start, end, require_blosc=False)
    with DsecReaderCache(require_blosc=False) as reader:
        for _ in range(2):
            actual = reader.read_window(path, start, end)
            assert actual.keys() == expected.keys()
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])
                assert actual[key].dtype == expected[key].dtype


def test_empty_stream_parity(tmp_path):
    path = event_file(tmp_path / 'empty.h5', times=())
    with DsecReaderCache(require_blosc=False) as reader:
        actual = reader.read_window(path, 0, 2_000_000)
        expected = read_dsec_window(path, 0, 2_000_000, require_blosc=False)
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key])
            assert actual[key].dtype == expected[key].dtype


def test_reuse_lru_eviction_and_close_release_file_handles(tmp_path):
    paths = [event_file(tmp_path / f'{index}.h5') for index in range(3)]
    with DsecReaderCache(2, 1, require_blosc=False) as reader:
        for path in paths[:2]:
            reader.read_window(path, 1_000_000, 1_001_000)
        first = reader._events[str(paths[0].resolve())][0]
        second = reader._events[str(paths[1].resolve())][0]
        reader.read_window(paths[0], 1_001_000, 1_002_000)
        assert reader._events[str(paths[0].resolve())][0] is first
        reader.read_window(paths[2], 1_000_000, 1_001_000)
        assert first.id.valid
        assert not second.id.valid
        third = reader._events[str(paths[2].resolve())][0]
        assert len(reader._events) == 2
    assert not first.id.valid and not third.id.valid
    reader.close()
    with pytest.raises(RuntimeError, match='closed'):
        reader.read_window(paths[0], 0, 1)
    with pytest.raises(RuntimeError, match='closed'):
        reader.__enter__()


def test_map_cache_is_bounded_readonly_and_does_not_change_invalid_entries(tmp_path):
    paths = [map_file(tmp_path / f'map{index}.h5') for index in range(2)]
    with DsecReaderCache(1, 1, require_blosc=False) as reader:
        first = reader.load_map(paths[0])
        np.testing.assert_array_equal(first, load_rectify_map(paths[0]))
        assert reader.load_map(paths[0]) is first
        with pytest.raises(ValueError, match='read-only'):
            first[1, 1] = [0, 0]
        reader.load_map(paths[1])
        assert len(reader._maps) == 1
        assert reader.load_map(paths[0]) is not first


def test_pickle_does_not_serialize_or_close_parent_hdf5_handles(tmp_path):
    path = event_file(tmp_path / 'events.h5')
    mapping = map_file(tmp_path / 'map.h5')
    with DsecReaderCache(1, 1, require_blosc=False) as original:
        expected = original.read_window(path, 1_001_000, 1_002_000)
        original.load_map(mapping)
        handle = original._events[str(path.resolve())][0]
        with pickle.loads(pickle.dumps(original)) as worker:
            assert not worker._events and not worker._maps
            actual = worker.read_window(path, 1_001_000, 1_002_000)
            np.testing.assert_array_equal(actual['t'], expected['t'])
            assert worker._events[str(path.resolve())][0] is not handle
        assert handle.id.valid


def test_changed_pid_discards_inherited_handles_before_read(tmp_path, monkeypatch):
    path = event_file(tmp_path / 'events.h5')
    with DsecReaderCache(require_blosc=False) as reader:
        expected = reader.read_window(path, 1_001_000, 1_002_000)
        inherited = reader._events[str(path.resolve())][0]
        new_pid = reader._pid + 1
        monkeypatch.setattr('pfe_events.io.os.getpid', lambda: new_pid)
        actual = reader.read_window(path, 1_001_000, 1_002_000)
        assert reader._pid == new_pid
        assert not inherited.id.valid
        assert reader._events[str(path.resolve())][0] is not inherited
        np.testing.assert_array_equal(actual['t'], expected['t'])


def test_spawned_worker_reopens_locally_and_keeps_parent_handle_valid(tmp_path):
    path = event_file(tmp_path / 'events.h5')
    context = multiprocessing.get_context('spawn')
    queue = context.Queue()
    with DsecReaderCache(require_blosc=False) as reader:
        reader.read_window(path, 0, 2_000_000)
        parent_handle = next(iter(reader._events.values()))[0]
        worker = context.Process(target=spawned_read, args=(reader, path, queue))
        worker.start()
        try:
            actual = queue.get(timeout=20)
            worker.join(timeout=10)
            assert worker.exitcode == 0
            assert actual['pid'] == worker.pid != os.getpid()
            assert actual['times'] == [1_001_000, 1_001_000, 1_001_999]
            assert actual['entries'] == 1 and actual['closed']
            assert parent_handle.id.valid
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
            queue.close()
            queue.join_thread()


def test_failed_schema_does_not_leave_a_retained_handle(tmp_path, monkeypatch):
    path = event_file(tmp_path / 'bad.h5')
    with h5py.File(path, 'a') as handle:
        del handle['events/p']
    opened = []
    original = h5py.File

    def track(*args, **kwargs):
        handle = original(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr('pfe_events.io.h5py.File', track)
    with DsecReaderCache(require_blosc=False) as reader:
        with pytest.raises(ValueError, match='events/p'):
            reader.read_window(path, 0, 2_000_000)
        assert not reader._events
        assert len(opened) == 1 and not opened[0].id.valid


def test_context_exception_closes_retained_handles(tmp_path):
    path = event_file(tmp_path / 'events.h5')
    reader = DsecReaderCache(require_blosc=False)
    with pytest.raises(ValueError, match='synthetic'):
        with reader:
            reader.read_window(path, 0, 2_000_000)
            handle = next(iter(reader._events.values()))[0]
            raise ValueError('synthetic')
    assert reader.closed and not handle.id.valid


@pytest.mark.parametrize('kwargs', [
    {'max_event_files': 0}, {'max_event_files': True}, {'max_event_files': 1.5},
    {'max_rectify_maps': -1}, {'max_rectify_maps': False}, {'require_blosc': 1},
])
def test_invalid_cache_options_rejected(kwargs):
    with pytest.raises(ValueError):
        DsecReaderCache(**kwargs)


@pytest.mark.parametrize('start,end', [(1.5, 2), (1, False), (2, 1)])
def test_cache_rejects_invalid_window_before_opening(tmp_path, start, end):
    with DsecReaderCache(require_blosc=False) as reader:
        with pytest.raises((TypeError, ValueError)):
            reader.read_window(tmp_path / 'absent.h5', start, end)
        assert not reader._events


def test_opt_in_dataset_matches_default_and_closes_resources(tmp_path, monkeypatch):
    import torch
    from pfe_events.mod_data import ModFrameDataset

    monkeypatch.setattr('pfe_events.io._load_plugins', lambda require_blosc: None)
    events = event_file(tmp_path / 'events.h5')
    mapping = map_file(tmp_path / 'map.h5', shape=(480, 640))
    annotation = tmp_path / 'boxes.txt'
    annotation.write_text('0 0 4 4\n', encoding='utf-8')
    row = {'sequence': 'synthetic_train', 'split': 'train', 'annotation_index': 1,
           'original_image_index': 0, 't_end_us': 1_002_000,
           'coordinate_frame': 'event_left_rectified', 'coordinates_verified': True,
           'temporal_verified': True, 'event_path': str(events.resolve()),
           'rectify_map_path': str(mapping.resolve()), 'annotation_path': str(annotation.resolve()),
           'rgb_path': str((tmp_path / 'unused.png').resolve())}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'rows': [row]}), encoding='utf-8')
    default = ModFrameDataset(manifest, 'train', 12, require_rgb=False)
    assert default.io_cache is None
    expected_image, expected_target = default[0]
    with ModFrameDataset(manifest, 'train', 12, require_rgb=False, cache_io=True) as dataset:
        for _ in range(2):
            image, target = dataset[0]
            assert torch.equal(image, expected_image)
            assert target.keys() == expected_target.keys()
            assert all(torch.equal(target[k], expected_target[k]) for k in target)
        handle = next(iter(dataset.io_cache._events.values()))[0]
    assert not handle.id.valid
    with pytest.raises(RuntimeError, match='closed'):
        dataset[0]
    with ModFrameDataset(manifest, 'train', 12, require_rgb=False, cache_io=True,
                         include_event_metadata=True) as logged:
        image, target = logged[-1]
        assert torch.equal(image, expected_image)
        assert all(torch.equal(target[k], expected_target[k]) for k in expected_target)
        assert target['raw_event_count'].dtype == torch.int64
        assert target['raw_event_count'].item() == 5
        assert target['rectified_event_count'].item() == 4
        assert target['sample_index'].item() == 0
