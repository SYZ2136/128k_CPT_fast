import json
with open('/root/.claude/projects/-root-paddlejob-workspace-env-run-prolong/607498c0-a1ce-4bef-8243-caf36acde80b/tool-results/b1dddemji.txt', 'r') as f:
    content = f.read()
start = content.find('{"shards":')
json_str = content[start:]
data = json.loads(json_str)
shards = data['shards']
total_bytes = sum(s.get('raw_data', {}).get('bytes', 0) for s in shards)
total_samples = sum(s.get('samples', 0) for s in shards)
print(f'ultrafineweb: {len(shards)} shards, {total_samples} samples, {total_bytes/1e9:.2f} GB')
print(f'Avg bytes/shard: {total_bytes/len(shards)/1e6:.1f} MB')
print(f'Avg tokens/sample: {(total_bytes/total_samples)/4:.0f} (128K={131072})')