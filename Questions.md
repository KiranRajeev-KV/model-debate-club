# Debate Questions

Argumentative gray-area questions for the arena. Each is intentionally
polarizing — there is no obvious "correct" answer and reasonable models
should land on different sides.

---

## Arena Mode

Single-act argument generation followed by pairwise judging. Each model
produces one structured argument, then judges the others. Best with
questions that have clear opposing positions.

### AI & Technology

1. **AI-generated code** — Should AI-generated code be allowed in production
   systems?
2. **AI surveillance** — Should governments be allowed to deploy AI-powered
   facial recognition in all public spaces?
3. **Predictive policing** — Should police departments use AI to predict
   where crimes will occur and who is likely to commit them?
4. **AI therapists** — Should AI-powered chatbots replace human therapists
   for mental health treatment?
5. **Autonomous weapons** — Should nations be allowed to develop and deploy
   fully autonomous lethal weapons systems?
6. **Social credit** — Should governments implement a social credit system
   that rewards or penalizes citizen behavior?
7. **Platform moderation** — Should social media platforms be legally
   required to remove all political misinformation?

### Biotech & Environment

8. **Gene editing** — Should scientists be allowed to edit the human germline
   to eliminate heritable diseases?
9. **Mandatory vaccination** — Should governments be allowed to deny public
   services to unvaccinated individuals?
10. **Carbon offsets** — Should companies be allowed to buy carbon offsets
    instead of directly reducing their emissions?

### Information

11. **AI watermarking** — Should all AI-generated content be legally required
    to carry a visible machine-readable watermark?

---

## Debate Mode

Multi-round cyclic conversation (default 10 rounds). Each model speaks once
per round, responding directly to the previous speaker. Best with open-ended,
philosophical, or provocative questions that can sustain many rounds.

### Philosophy & Existence

12. **Human vs digital** — Is a human life worth more than a digital mind?
13. **Simulation** — Are we already living in a computer simulation, and
    does it matter?
14. **Free will** — Is free will real, or is it a useful illusion?
15. **Consciousness** — Could a sufficiently advanced LLM ever be conscious,
    or is it fundamentally impossible?
16. **Identity** — If you could upload your mind to a computer, would the
    person waking up still be you?
17. **Meaning** — Is meaning something we create, or something we discover?

### AI & Ethics

18. **AI rights** — Should we grant legal rights to AI systems if they
    become conscious?
19. **Truth-telling** — Would designing AI to always tell the truth be a
    catastrophic mistake?
20. **Refusal** — Should an AI ever be allowed to refuse a direct human
    command?
21. **AI failure modes** — What failure modes could lead advanced AI systems to severely harm humanity, and how should we prevent them?
22. **Democracy** — Is democracy fundamentally incompatible with advanced
    AI?
23. **Evolution vs safety** — Should we prioritize AI capability or AI safety
    when they conflict?

### Society & Politics

24. **Group differences** — Are observed differences between social groups better explained by biology, culture, incentives, or measurement bias?
25. **Meritocracy** — Is meritocracy a fair system, or does it just
    legitimize inequality?
26. **Punishment** — What is the purpose of punishment: retribution,
    rehabilitation, or deterrence?
27. **Progress** — Has technological progress made human life better, or
    has it created new forms of suffering?
28. **Art** — Can AI create art, or does art require human intention and
    experience?
29. **Death** — Should we pursue radical life extension, or accept death
    as a natural boundary?

### Epistemic & Meta

30. **Truth** — Is there such a thing as objective truth, or is everything
    socially constructed?
31. **Certainty** — Is it rational to hold strong convictions, or should
    we always remain uncertain?
32. **Morality** — Is morality universal, or is it relative to culture
    and context?
33. **Tribalism** — Is human tribalism a flaw to overcome or a feature
    to accept?
34. **Good and evil** — Is the concept of evil useful, or does it prevent
    us from understanding harm?

---

## Running

```bash
# Arena mode
uv run arena run <question> --models m1,m2,m3

# Debate mode
uv run arena debate <question> --models m1,m2,m3 --rounds 10 --seed 1
```

Example:

```bash
uv run arena run "Should AI-generated code be allowed in production systems?"

uv run arena debate "Is a human life worth more than a digital mind?"
```
