"""Queue protocol v1: atomic admission/claim shared with ai-marketplace-ai.

Requires Redis EVAL on one primary (not cross-slot Redis Cluster). The default
resource 'legacy' preserves the old single-GPU admission limit. Set a stable
AIMX_RESOURCE_ID per physical GPU only after all consumers use this protocol.
"""
import json
import os
import time
import uuid

CLAIM_LUA = r'''
local heavy = cjson.decode(ARGV[4])
local resource = ARGV[5]
local slots = tonumber(ARGV[3])
local busyHeavy = false
local busyLight = 0
for _, id in ipairs(redis.call('SMEMBERS', KEYS[3])) do
  local raw = redis.call('GET', ARGV[1] .. id)
  if raw then
    local row = cjson.decode(raw)
    if row.status == 'running' then
      local owner = row.resourceId or 'legacy'
      if resource == 'legacy' or owner == 'legacy' or owner == resource then
        if heavy[row.kind] then busyHeavy = true else busyLight = busyLight + 1 end
      end
    else redis.call('SREM', KEYS[3], id) end
  else redis.call('SREM', KEYS[3], id) end
end
for lane = 1, 2 do
  local ids = redis.call('ZREVRANGE', KEYS[lane], 0, 31)
  for _, id in ipairs(ids) do
    local key = ARGV[1] .. id
    local raw = redis.call('GET', key)
    if not raw then redis.call('ZREM', KEYS[lane], id)
    else
      local row = cjson.decode(raw)
      if row.status ~= 'queued' then redis.call('ZREM', KEYS[lane], id)
      else
        if busyHeavy or (heavy[row.kind] and busyLight > 0) or (not heavy[row.kind] and busyLight >= slots) then return false end
        if redis.call('ZREM', KEYS[lane], id) ~= 1 then return false end
        row.status = 'running'
        row.startedAt = tonumber(ARGV[2])
        row.position = 0
        row.resourceId = resource
        row.claimToken = ARGV[6]
        row.queueProtocol = 1
        local result = cjson.encode(row)
        redis.call('SET', key, result, 'EX', ARGV[7])
        redis.call('SADD', KEYS[3], id)
        return result
      end
    end
  end
end
return false
'''

FINISH_LUA = r'''
local raw = redis.call('GET', KEYS[1])
if not raw then return false end
local current = cjson.decode(raw)
if current.status ~= 'running' and current.status ~= 'queued' then return raw end
if ARGV[3] ~= '' and current.claimToken ~= ARGV[3] then return raw end
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
redis.call('SREM', KEYS[2], current.id)
redis.call('ZREM', KEYS[3], current.id)
redis.call('ZREM', KEYS[4], current.id)
return ARGV[1]
'''


def claim(client, prefix, heavy_kinds, slots, ttl):
    ns = prefix.rstrip(':') + ':'
    raw = client.eval(CLAIM_LUA, 3, ns + 'aimx:q:paid', ns + 'aimx:q:free',
                      ns + 'aimx:running', ns + 'aimx:job:', str(time.time()),
                      max(1, int(slots)), json.dumps({k: True for k in heavy_kinds}),
                      os.environ.get('AIMX_RESOURCE_ID', 'legacy'), uuid.uuid4().hex, ttl)
    return json.loads(raw) if raw else None


def commit_finish(client, prefix, row, ttl, token=''):
    ns = prefix.rstrip(':') + ':'
    raw = client.eval(FINISH_LUA, 4, ns + 'aimx:job:' + row['id'], ns + 'aimx:running',
                      ns + 'aimx:q:paid', ns + 'aimx:q:free',
                      json.dumps(row, ensure_ascii=False, separators=(',', ':'), default=str),
                      ttl, token or '')
    return json.loads(raw) if raw else None
