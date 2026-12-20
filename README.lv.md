# Redis → Triton

[English](./README.md) · [Русский](./README.ru.md) · **Latviešu**

Lasiet attēlus no Redis Streams, izpildiet maršrutētāja atlasītos modeļus un publicējiet vienu rezultātu katram attēlam. Triton serverī izmanto DALI, lai dekodētu un sagatavotu JPEG attēlus.

Darba procesa palaišana

Vajadzīgs Python 3.12+, uv, Redis 6.2+ un Triton ar modeļu repozitoriju. Failā [worker.yaml](examples/worker.yaml) norādiet adreses un modeļu nosaukumus. Katram procesam piešķiriet unikālu `consumer`. Procesi ar vienādu `group` sadala slodzi. Izvēlieties vienu klienta profilu.

```bash
uv sync --dev --extra triton-26-09
# Альтернативный профиль: uv sync --dev --extra triton-25-03
uv run triton-connector validate-config --config examples/worker.yaml
uv run triton-connector run --config examples/worker.yaml
```

Norādiet JPEG baitus laukā `image_bytes` vai pieejamu UTF-8 ceļu laukā `image_path`. Papildus var nodot MessagePack vārdnīcu `metadata` un Unix laiku milisekundēs `timestamp_ms`. Saglabājiet rezultāta lauku `data`, lai apskatītu sākotnējos laukus, statusu, prognozes un katra modeļa kļūdas.

```bash
uv run triton-connector inspect-output output.msgpack
```

Atkopšana

Rindā pēc noklusējuma glabā līdz 100 000 atsaucēm ne ilgāk kā 30 minūtes no ievietošanas. Izstumtie un novecojušie uzdevumi saņem statusu `skipped`. Publicēšana un XACK ir atomāra darbība. Pēc avārijas, beidzoties rezervācijas termiņam, modelis var darboties atkārtoti. Saglabājiet neapstiprinātos ierakstus ievades plūsmā. SIGINT vai SIGTERM aptur lasīšanu un ļauj pabeigt darbu atvēlētajā laikā.

[Metrics (EN)](DOCS.md#metrics)

Pārbaudes

```bash
uv run python scripts/check_quality.py
uv run pytest tests/integration/test_adapters_redis.py -m integration
```
