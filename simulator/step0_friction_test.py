"""Step 0 friction scale test. Per rupee owed:
reward = recovery_chance - cost/bill - friction_rate * remaining_months
Recovery chances are deliberately optimistic single decision values (assumptions)."""
arms = {
 # name: (cause it is best suited to, recovery chance, cost rupees, friction rate, basis)
 "1 Retry immediately":   ("processing error",  0.60, 5,  0.00, "assumption: glitches clear on a quick retry"),
 "2 Retry on a schedule": ("insufficient funds",0.65, 5,  0.03, "60 to 70% after 3 to 5 day wait (secondary)"),
 "3 Email":               ("insufficient funds",0.1325,0, 0.06, "day 0 email 13.25% (Baremetrics via Orb)"),
 "4 Update prompt":       ("expired card",      0.68, 0,  0.13, "68% update details (PYMNTS)"),
 "7 Escalate":            ("suspected fraud",   0.50, 50, 0.14, "assumption, no source"),
}
# best zero friction alternative for each cause on a normal day (no action, grace): recovers ~0 for hard causes
alt = {"processing error":0.02,"insufficient funds":0.02,"expired card":0.0,"suspected fraud":0.0}
bills=[199,499,1499]
print("Break even remaining months (arm beats no action on a normal day only below this):")
for a,(c,r,cost,f,b) in arms.items():
    row=[]
    for bill in bills:
        gain=r-cost/bill-alt[c]
        row.append("never loses" if f==0 else f"{gain/f:5.1f}")
    print(f"{a:24s} {c:18s} ", "  ".join(row))
print("\nLast day before cutoff, expired card, bill 499 (adds (1-recovery)*22%*months to every arm):")
for M in [4.6,12,32]:
    upd = 0.68-0.13*M-(1-0.68)*0.22*M
    none= 0-0.22*M
    print(f"M={M:5.1f}  update prompt {upd:6.2f}  no action {none:6.2f}  winner {'update' if upd>none else 'none'}")
