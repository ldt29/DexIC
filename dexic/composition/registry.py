"""Evidence-scoped skills: historical rates are unconditional cohort rates, not new results."""
from dexic.composition.common import T,A,sha

def registry(robot='H2'):
 if robot=='H2':
  return {'robot':'H2','skills':[
   {'name':'box_cycle','inputs':['measured_snapshot','object_id','registered_target'],'historical_evidence':'artifacts/h2-chain-order-v317/REPORT.md','historical_counts':{'five_object_box_lift':[18,14,13,9],'six_object_box_lift':[20,16,14,14,12],'denominator_each':20},'preconditions':['root_height>=0.5','root_up>=0.5','finite','only a as first; other boxes bind scene and geometry together'],'postconditions':['native completion','audit_object.py verified_floor_lift','native release, handback, departure and standing transition'],'retries_registered':0},
   {'name':'stand_cycle','historical_evidence':'artifacts/h2-chain-order-v317/REPORT.md','historical_counts':{'five_object_lift':8,'six_object_lift':10,'final_place_handback_departure':5,'denominator_each':20},'preconditions':['previous cycles passed','finite upright live snapshot'],'postconditions':['native completion','audit_object.py verified_floor_lift','native stand_placed verified','stand_handback placed','stand_departure clear'],'retries_registered':0}],
   'historical_full_chain':[8,20],'historical_complete_task':[5,20],'rate_scope':'historical fixed order, shared checkpoints; arbitrary reordering is new evaluation, not historically established','target_contract':'A_ID / B_ID are frozen category clip endpoints translated/rotated to measured initial object pose; no long carry','source_sha256':{p.name:sha(p) for p in (T/'vendor/h2').glob('*.py')}}
 return {'robot':'G1','protocol_sha256':sha(T/'vendor/g1/settled_protocol.txt'),
  'skills':[{'name':'box_cycle','historical_stage_lift_counts':{'five':[10,10],'six':[10,10,8]},'denominator_each':10,'preconditions':['finite root height>=0.4 / up>=0.5','category compatible slot','first entry a only'],'postconditions':['v284 lift_verified','native completion','180 step release without fall'],'retries_registered':0},
            {'name':'stand_cycle','historical_stage_lift_counts':{'five':[10,10,8],'six':[10,10,8]},'denominator_each':10,'preconditions':['category compatible slot','earlier stage success'],'postconditions':['v284 lift_verified','native completion','180 step release without fall'],'retries_registered':0}],
  'historical_five_both':[5,10],'historical_six_both':[6,10],
  'order_contract':'anchor a first and final protocol object last; permute only same-category physical instances; no arbitrary policy/asset substitution',
  'rate_scope':'historical fixed category order, per-category shared checkpoints, unconditional per-stage rates; permutation is a new evaluation',
  'strict_final':'unchanged evaluate_five/six + settled_protocol; require both strict and upright',
  'source_sha256':{p.name:sha(p) for p in (T/'vendor/g1').glob('*.py')}}
