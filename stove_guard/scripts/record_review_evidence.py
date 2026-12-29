"""Copy small audit evidence into version control, keeping images/weights local."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from stove_guard.dataset_integrity import sha256


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root=Path(__file__).resolve().parents[1]
    out=root/'docs/evidence';out.mkdir(exist_ok=True)
    review=root/'outputs/flame-review'
    audit=json.loads((review/'audit.json').read_text(encoding='utf-8'))
    audit['items_count']=len(audit.pop('items'))
    audit['full_report_sha256']=sha256(review/'audit.json')
    (out/'flame_group_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    external=json.loads((review/'cross_source_metrics.json').read_text(encoding='utf-8'))
    external['raw_report_sha256']=sha256(review/'cross_source_metrics.json')
    external['semantic_review']={
        'valid_for_accuracy_claim':False,
        'reason':'A source class-4 fire box covers a blue-and-white plate. Composite images have no component lineage. Source-label scores are diagnostic only.',
        'evidence_sample':'09_negative_2 in demo_sample_spec.json',
        'reviewed_at':datetime.now(timezone.utc).isoformat(),
        'retraining_decision':'Do not merge all v9 fire/gas labels. A separate small one-class candidate uses only visually screened gas samples.'}
    (out/'flame_cross_source_diagnostic.json').write_text(json.dumps(external,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    shutil.copyfile(root/'outputs/defense_demo_pack/results.json',out/'defense_demo_results.json')
    pack=json.loads((out/'defense_demo_results.json').read_text(encoding='utf-8'))
    curated=[dict(name=i['name'],source_path=i['source_path'],input_sha256=i['input_sha256'],expected=i['expected']['flame'],
                  actual=i['actual']['flame'],review_note=i['review_note']) for i in pack['samples'] if i['evidence_scope']=='curated_cross_source_flame_diagnostic']
    (out/'curated_flame_presence.json').write_text(json.dumps(dict(
        model='old baseline in defense_demo_results.json',selection='Purposeful samples selected after baseline diagnostics. Not an unbiased or blind metric set.',
        interpretation='four visibly lit blue-flame failures and five reviewed no-visible-flame examples. Never report a population accuracy from this sample.',
        samples=curated),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    manifest=root/'data/processed/flame_candidate_v3_reviewed/manifest.json'
    if manifest.exists():
        data=json.loads(manifest.read_text(encoding='utf-8'))
        data['manifest_sha256']=sha256(manifest)
        (out/'flame_candidate_dataset.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    run=root/'models/runs/flame_candidate_v3_reviewed_10ep_noamp'
    if (run/'reviewed_test.json').exists():
        shutil.copyfile(run/'reviewed_test.json',out/'flame_candidate_test.json')
        shutil.copyfile(run/'results.csv',out/'flame_candidate_training.csv')
    shutil.copyfile(root/'outputs/review-pytest.txt',out/'review_pytest.txt')
    for filename in ['review-cli-help.json','review-js-tests.txt','review-pages.txt']:
        if (root/'outputs'/filename).exists(): shutil.copyfile(root/'outputs'/filename,out/filename)
    if (root/'outputs/review-pytest-final.txt').exists():
        shutil.copyfile(root/'outputs/review-pytest-final.txt',out/'review_pytest_final.txt')
    if (review/'candidate_comparison.json').exists():
        shutil.copyfile(review/'candidate_comparison.json',out/'flame_candidate_comparison.json')
    if (root/'outputs/defense_demo_candidate/results.json').exists():
        shutil.copyfile(root/'outputs/defense_demo_candidate/results.json',out/'defense_candidate_results.json')
    print('Recorded',out)


if __name__=='__main__': main()
