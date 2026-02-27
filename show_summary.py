import json

with open('output/system_summary.json', 'r') as f:
    d = json.load(f)

print('=== DIGITAL TWIN SYSTEM SUMMARY ===')
print(f"Condition: {d['predicted_condition']}")
print(f"Confidence: {d['confidence']*100:.1f}%")
print(f"RPN: {d['fmea']['rpn']}")
print(f"Risk Level: {d['fmea']['risk_level']}")
print(f"Recommendation: {d['fmea']['recommendation']}")
print()
print("Probabilities:")
for cond, prob in d['probabilities'].items():
    print(f"  {cond}: {prob:.3f}")
