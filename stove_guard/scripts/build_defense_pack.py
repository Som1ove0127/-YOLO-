"""Build a local, attributed success/failure demonstration pack using real models.

No browser upload is performed. These artifacts do not certify browser E2E.
"""
from datetime import datetime, timezone
import argparse
import csv
import html
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from stove_guard.dataset_integrity import sha256
from stove_guard.dataset_prepare_kitchen_safety import _io_path
from stove_guard.notifier import Notifier
from stove_guard.service import MonitorService
from stove_guard.storage import Storage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flame-weights', help='Explicit candidate weights, application settings are unchanged')
    parser.add_argument('--output', default='outputs/defense_demo_pack')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=root/args.output
    flame_weights=Path(args.flame_weights) if args.flame_weights else root/'models/runs/gc_kitchen_v6_baseline_10ep_noamp/weights/best.pt'
    if not flame_weights.is_absolute(): flame_weights=root/flame_weights
    if not flame_weights.is_file(): raise FileNotFoundError(flame_weights)
    weights_ref=str(flame_weights.relative_to(root)) if flame_weights.is_relative_to(root) else str(flame_weights)
    for folder in ('inputs','results','error_fixtures'): (out/folder).mkdir(parents=True,exist_ok=True)
    spec=json.loads((root/'docs/demo_sample_spec.json').read_text(encoding='utf-8'))
    storage=Storage(out/'verification.db')
    storage.set_setting('weights_path',str(flame_weights))
    service=MonitorService(storage,Notifier(storage,sound=False),out,sound=False)
    records=[]
    try:
        before=storage.count_events()
        for item in spec['samples'] + [dict(name='16_synthetic_empty',expected={'flame':False,'person':False,'pot':False},
                evidence_scope='synthetic_functional_demo',source_url='',license='Project generated',
                review_note='程序生成的纯灰背景，只作功能演示，不作为真实负样本或误报率依据。')]:
            item=dict(item)
            if 'source_path' in item:
                path=root/item['source_path']
                with open(_io_path(path),'rb') as f:
                    import hashlib
                    digest=hashlib.sha256(f.read()).hexdigest()
                if digest!=item['source_sha256']: raise ValueError('Source hash changed: '+str(path))
                with Image.open(_io_path(path)) as image:
                    im=image.convert('RGB')
                if item.get('crop'): im=im.crop(item['crop'])
            else:
                im=Image.new('RGB',(640,360),(128,128,128))
            input_path=out/'inputs'/(item['name']+'.jpg')
            im.save(input_path,quality=95)
            frame=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
            result=service.detect_image(frame)
            (out/'results'/(item['name']+'.jpg')).write_bytes(result.pop('jpeg'))
            actual={key:result.get(key) for key in ('flame','person','pot')}
            mismatch=[key for key,value in item['expected'].items() if actual[key] is not value]
            item.update(input='inputs/'+input_path.name,output='results/'+input_path.name,
                        input_sha256=sha256(input_path),actual=actual,mismatches=mismatch,
                        result=result)
            records.append(item)
            print(item['name'],actual,'mismatch',mismatch,flush=True)
        assert storage.count_events()==before
    finally:
        service.stop();storage.close()
    # Explicit fixtures for file-size/content handling, not real photos.
    (out/'error_fixtures/corrupt.jpg').write_bytes(b'This is intentionally not a JPEG.')
    with (out/'error_fixtures/oversize.jpg').open('wb') as f: f.write(b'\0'*(10*1024*1024+1))
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),selection=spec['selection'],review=spec['review'],
                browser_upload_e2e='NOT VERIFIED - client upload permission gate denied. This script only invokes local model code.',
                events_unchanged=True,samples=records)
    report['weights']={}
    for name,path in {
        'flame':weights_ref,
        'cookware':'models/runs/kitchen_safety_pot_v2_grouped_30ep_noamp/weights/best.pt',
        'person':'models/pretrained/yolo11n.pt'}.items():
        report['weights'][name]=dict(path=path,sha256=sha256(root/path))
    (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fields=['name','source_path','source_url','license','evidence_scope','review_note','input_sha256']
    with (out/'sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    cards=[]
    sheet=Image.new('RGB',(1000,((len(records)+3)//4)*220),'white');draw=ImageDraw.Draw(sheet)
    for k,item in enumerate(records):
        image=Image.open(out/item['output']);image.thumbnail((245,175));x,y=(k%4)*250,(k//4)*220;sheet.paste(image,(x,y))
        draw.text((x,y+176),item['name'][:33],fill='black')
        draw.text((x,y+191),'MISMATCH '+','.join(item['mismatches']) if item['mismatches'] else 'REVIEW localization' if item.get('localization_issue') else 'PRESENCE MATCH only',fill='black')
        esc=html.escape
        cards.append(f'<article><h2>{esc(item["name"])}</h2><div class="pair"><a href="{item["input"]}"><img src="{item["input"]}" alt="输入图片"></a><a href="{item["output"]}"><img src="{item["output"]}" alt="实际检测结果"></a></div>'
                     f'<p>预期 {esc(str(item["expected"]))}</p><p>实际 {esc(str(item["actual"]))}</p><p>不一致项 {esc(str(item["mismatches"]))}</p>'
                     f'<p>{esc(item["review_note"])}</p><p>用途 {esc(item["evidence_scope"])}</p><p>来源 {esc(item.get("source_url","本项目生成"))}</p></article>')
    sheet.save(out/'contact_sheet.jpg')
    (out/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>灶台守护答辩样例</title>'
        '<style>body{font-family:system-ui;margin:24px;background:#f5f6f8;color:#18232b}article{background:white;padding:20px;margin:20px 0;border:1px solid #ccc}h2{font-size:20px}.pair{display:flex;gap:16px}.pair a{width:50%}img{max-width:100%;max-height:480px}p{overflow-wrap:anywhere}</style>'
        '<h1>答辩图片与实际检测结果</h1><p>左侧输入，右侧实际输出。可以离线打开。失败案例有意保留。该样例包经过挑选，不能计算模型准确率。</p>'
        '<p>火焰权重 '+html.escape(weights_ref)+'。基线或候选均为开发模型。合成空背景与开发数据不得作为真实独立实验。图片上传浏览器全流程仍待客户端放行后验收。</p>'+''.join(cards)+'</html>',encoding='utf-8')
    (out/'使用说明.md').write_text('''# 答辩样例包

双击 index.html 可离线查看原图与实际输出。inputs 文件夹中的 JPG 用于 Web 图片检测页面选图。results 中是此次模型推理保存的备用结果。

先展示锅具和完整人体，再展示开发场景灶火、反光、无火背景，最后主动展示蓝火漏检。检测不到不能解释为安全。

sources.csv 保留来源、许可声明、用途和文件哈希，results.json 保留模型哈希、阈值相关输出、实际框和不一致项。许可来自用户提供的数据集声明，个别网络图片的上游权属尚未独立核验，不应直接对外再发布整包。

error_fixtures/corrupt.jpg 是故意损坏文件，应得到无效图片提示。oversize.jpg 是超过 10 MB 的无效测试文件，应先提示大小超限。二者均为测试夹具，不是照片。

这里没有进行浏览器自动选图，不代表浏览器上传端到端验收通过。单张图片不启动离人计时、事件与通知，也不能判断真实干烧。
''',encoding='utf-8')
    shutil.make_archive(str(out), 'zip', out)
    print('PACK',str(out), 'images',len(records), 'mismatches',sum(bool(i['mismatches']) for i in records),flush=True)


if __name__=='__main__': main()
