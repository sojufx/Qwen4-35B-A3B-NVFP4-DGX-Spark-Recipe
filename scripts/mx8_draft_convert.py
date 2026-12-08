"""Convert the DFlash2 drafter's five MLP gate/up pairs to MXFP8 (everything else stays BF16).

CPU only. Unchanged files are hard-linked; the output loads only with patches/dflash.py mounted.
Usage: python3 mx8_draft_convert.py --source <Qwen4-35B-A3B-Dflash2> --output <Qwen4-35B-A3B-Dflash2-MXFP8-gateup>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct

from mx8_convert import compare_tensor, require, rewrite, scale_key, size, write_json


def build(source, candidate):
    staging = candidate.with_name(candidate.name + '.partial')
    filename = 'model.safetensors'
    with (source / filename).open('rb') as stream:
        header_size = struct.unpack('<Q', stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    metadata = header.pop('__metadata__', None)
    layout = (8 + header_size, header, metadata)
    config = json.loads((source / 'config.json').read_text())
    require(config['architectures'] == ['DFlash2DraftModel'] and config['num_hidden_layers'] == 5,
            'Expected the 5-layer DFlash2 drafter')
    selected = {f'layers.{index}.mlp.{part}.weight': 'gate_up' for index in range(5) for part in ('gate_proj', 'up_proj')}
    for name in selected:
        require(header[name]['shape'] == [6144, 2048] and header[name]['dtype'] == 'BF16', name)
    require(not candidate.exists(), f'Output exists: {candidate}')
    require(not staging.exists(), f'Remove the leftover {staging}')
    staging.mkdir()
    try:
        for item in source.iterdir():
            if item.name not in (filename, 'config.json', 'model.safetensors.index.json'):
                if item.is_dir():
                    shutil.copytree(item, staging / item.name, copy_function=os.link, symlinks=True)
                else:
                    os.link(item, staging / item.name, follow_symlinks=False)
        config['dflash_gate_up_quantization'] = {
            'quant_algo': 'MIXED_PRECISION',
            'quantized_layers': {name.removesuffix('.weight'): {'quant_algo': 'MXFP8', 'group_size': 32} for name in selected},
            'packed_modules_mapping': {'gate_up_proj': ['gate_proj', 'up_proj']},
        }
        write_json(staging / 'config.json', config)
        rewrite(source / filename, staging / filename, layout, selected)
        original_bytes = sum(map(size, header.values()))
        candidate_bytes = original_bytes - sum(size(header[name]) * 31 // 64 for name in selected)
        weight_map = dict.fromkeys(header, filename) | {scale_key(name): filename for name in selected}
        write_json(staging / 'model.safetensors.index.json',
                   {'metadata': {'total_size': candidate_bytes}, 'weight_map': weight_map})
        with (source / filename).open('rb') as original, (staging / filename).open('rb') as converted:
            output_header_size = struct.unpack('<Q', converted.read(8))[0]
            output_header = json.loads(converted.read(output_header_size))
            errors = {}
            for name, spec in header.items():
                entry = output_header[name]
                if name in selected:
                    scale = output_header[scale_key(name)]
                    require(entry['dtype'] == 'F8_E4M3' and entry['shape'] == spec['shape'], name)
                    require(scale['dtype'] == 'U8' and scale['shape'] == [6144, 64], scale_key(name))
                    errors[name] = compare_tensor(original, converted, spec, entry, scale,
                                                  8 + header_size, 8 + output_header_size)[0]
                else:
                    require((entry['dtype'], entry['shape']) == (spec['dtype'], spec['shape']), name)
                    original.seek(8 + header_size + spec['data_offsets'][0])
                    converted.seek(8 + output_header_size + entry['data_offsets'][0])
                    require(hashlib.sha256(original.read(size(spec))).digest()
                            == hashlib.sha256(converted.read(size(entry))).digest(), f'{name} changed')
        receipt = {'input_bytes': original_bytes, 'output_bytes': candidate_bytes,
                   'untouched_tensors': len(header) - len(errors), 'relative_l2': errors}
        write_json(staging / 'draft-mx8-validation.json', receipt)
        staging.rename(candidate)
        print(json.dumps(receipt, indent=2), flush=True)
    except BaseException:
        shutil.rmtree(staging)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
