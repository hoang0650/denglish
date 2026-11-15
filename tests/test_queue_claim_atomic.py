import json
from concurrent.futures import ThreadPoolExecutor
import fakeredis
from queue_claim import claim, commit_finish


def enqueue(client, jid, kind='tts', lane='paid', score=1):
    client.set('test:aimx:job:' + jid, json.dumps({'id': jid, 'status': 'queued', 'kind': kind}))
    client.zadd('test:aimx:q:' + lane, {jid: score})


def test_64_competing_consumers_execute_a_job_once():
    client = fakeredis.FakeRedis(decode_responses=True)
    enqueue(client, 'one')
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(lambda _: claim(client, 'test', {'video'}, 3, 3600), range(64)))
    assert len([r for r in rows if r]) == 1
    assert client.scard('test:aimx:running') == 1


def test_capacity_is_atomic_across_different_jobs():
    client = fakeredis.FakeRedis(decode_responses=True)
    for i in range(20):
        enqueue(client, str(i), score=i)
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(lambda _: claim(client, 'test', {'video'}, 3, 3600), range(64)))
    assert len([r for r in rows if r]) == 3
    assert client.zcard('test:aimx:q:paid') == 17


def test_heavy_job_uses_whole_resource_and_other_gpu_is_independent(monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    enqueue(client, 'video', 'video', score=10)
    enqueue(client, 'voice')
    monkeypatch.setenv('AIMX_RESOURCE_ID', 'gpu-a')
    assert claim(client, 'test', {'video'}, 3, 3600)['id'] == 'video'
    assert claim(client, 'test', {'video'}, 3, 3600) is None
    monkeypatch.setenv('AIMX_RESOURCE_ID', 'gpu-b')
    assert claim(client, 'test', {'video'}, 3, 3600)['id'] == 'voice'


def test_cancel_or_timeout_cannot_be_overwritten_by_late_success():
    client = fakeredis.FakeRedis(decode_responses=True)
    enqueue(client, 'one')
    running = claim(client, 'test', {'video'}, 3, 3600)
    cancelled = dict(running, status='cancelled')
    commit_finish(client, 'test', cancelled, 3600)
    late = commit_finish(client, 'test', dict(running, status='succeeded'), 3600, running['claimToken'])
    assert late['status'] == 'cancelled'
    assert client.scard('test:aimx:running') == 0


def test_wrong_claim_token_cannot_finish_job():
    client = fakeredis.FakeRedis(decode_responses=True)
    enqueue(client, 'one')
    running = claim(client, 'test', {'video'}, 3, 3600)
    unchanged = commit_finish(client, 'test', dict(running, status='succeeded'), 3600, 'wrong')
    assert unchanged['status'] == 'running'


def test_trailing_colon_namespace_matches_existing_production_keys():
    client = fakeredis.FakeRedis(decode_responses=True)
    client.set('production::aimx:job:one', json.dumps({'id': 'one', 'status': 'queued', 'kind': 'tts'}))
    client.zadd('production::aimx:q:paid', {'one': 1})
    running = claim(client, 'production:', {'video'}, 3, 3600)
    assert running['id'] == 'one'
    finished = commit_finish(client, 'production:', dict(running, status='succeeded'), 3600, running['claimToken'])
    assert finished['status'] == 'succeeded'
    assert json.loads(client.get('production::aimx:job:one'))['status'] == 'succeeded'
    assert client.scard('production::aimx:running') == 0
