# ai_studio.py
"""استوديو الذكاء الاصطناعي — جمع بيانات، تدريب، تنبؤ حيّ، نطق."""
import asyncio
import csv
import pickle
import random
import time
import uuid
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from pathlib import Path

from nicegui import ui

import audio
import mqtt_client


TITLE = 'استوديو الذكاء الاصطناعي'
ICON  = 'auto_awesome'
DESC  = ('يسجل تسلسل حركة القفاز ويتعلم ترتيبها زمنياً. سجّل كل كلمة في جلستين منفصلتين '
         'على الأقل، ثم جرّب التنبؤ الحيّ والنطق.')


# المسارات
DATA_DIR   = Path('data')
MODELS_DIR = Path('models')
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODELS_DIR / 'signo_model.keras'
MODEL_META_PATH = MODELS_DIR / 'signo_model_meta.pkl'

CHANNELS = ['flex1', 'flex2', 'flex3', 'flex4', 'flex5',
            'gx', 'gy', 'gz', 'ax', 'ay', 'az']
FEATURE_STEPS = 48
FEATURE_VERSION = 2
SEQUENCE_SECONDS = 2.4


# ═══════════════════════════════════════════════════════════
# أدوات الملفات
# ═══════════════════════════════════════════════════════════
def list_gestures():
    result = {}
    if not DATA_DIR.exists():
        return result
    for d in sorted(DATA_DIR.iterdir()):
        if d.is_dir():
            n = len(list(d.glob('*.csv')))
            if n > 0:
                result[d.name] = n
    return result


def save_sample(label, samples, session_id):
    safe = ''.join(c for c in label if c.isalnum() or c in '_- ')
    safe = safe.strip().replace(' ', '_') or 'gesture'
    label_dir = DATA_DIR / safe
    label_dir.mkdir(exist_ok=True)
    idx = 1
    while (label_dir / f'sample_{idx:03d}.csv').exists():
        idx += 1
    path = label_dir / f'sample_{idx:03d}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['session', 'time'] + CHANNELS
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for sample in samples:
            row = {'session': session_id, 'time': sample.get('time', 0)}
            for channel in CHANNELS:
                row[channel] = sample.get(channel, 0)
            w.writerow(row)
    return path


def delete_gesture(label):
    label_dir = DATA_DIR / label
    if not label_dir.exists():
        return 0
    n = 0
    for f in label_dir.glob('*.csv'):
        f.unlink()
        n += 1
    try:
        label_dir.rmdir()
    except Exception:
        pass
    return n


def extract_sequence(samples):
    """Resample a multichannel gesture into an ordered (time, channel) sequence."""
    if not samples:
        return [[0.0 for _ in CHANNELS] for _ in range(FEATURE_STEPS)]

    times = []
    for i, sample in enumerate(samples):
        try:
            times.append(float(sample.get('time', i)))
        except (TypeError, ValueError):
            times.append(float(i))
    if not (times[-1] > times[0] and all(
        times[i] >= times[i - 1] for i in range(1, len(times))
    )):
        times = [float(i) for i in range(len(samples))]

    channel_values = {}
    for channel in CHANNELS:
        values = []
        for sample in samples:
            try:
                values.append(float(sample.get(channel, 0)))
            except (TypeError, ValueError):
                values.append(0.0)
        channel_values[channel] = values

    sequence = []
    for step in range(FEATURE_STEPS):
        target = times[0] + (times[-1] - times[0]) * step / (FEATURE_STEPS - 1)
        right = bisect_right(times, target)
        if right <= 0:
            left = right = 0
            ratio = 0.0
        elif right >= len(times):
            left = right = len(times) - 1
            ratio = 0.0
        else:
            left = right - 1
            span = times[right] - times[left]
            ratio = (target - times[left]) / span if span > 0 else 0.0
        frame = []
        for channel in CHANNELS:
            values = channel_values[channel]
            frame.append(values[left] + ratio * (values[right] - values[left]))
        sequence.append(frame)
    return sequence


def load_all_samples():
    X, y, groups = [], [], []
    if not DATA_DIR.exists():
        return X, y, groups
    for label_dir in sorted(DATA_DIR.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for path in sorted(label_dir.glob('*.csv')):
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    rows = list(csv.DictReader(fh))
                if len(rows) < 3:
                    continue
                X.append(extract_sequence(rows))
                y.append(label)
                # الملفات القديمة لا تحفظ الجلسة؛ نجمعها في مجموعة واحدة
                # لكل كلمة حتى لا ندّعي اختباراً مستقلاً غير ممكن التحقق منه.
                session = next((row.get('session', '').strip() for row in rows
                                if row.get('session', '').strip()), '')
                groups.append(session or f'legacy:{label}')
            except Exception as e:
                print(f'[load] {path}: {e}', flush=True)
    return X, y, groups


def train_model(epochs, batch_size, test_size):
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError:
        return {'error': 'TensorFlow غير مثبت. ثبّته من requirements.txt ثم أعد تشغيل الموقع.'}

    X, y, groups = load_all_samples()
    if len(X) < 4:
        return {'error': f'العينات قليلة ({len(X)}). سجّل أمثلة أكثر لكل كلمة.'}
    classes = sorted(set(y))
    if len(classes) < 2:
        return {'error': f'تحتاج إلى كلمتين على الأقل. المسجل: {classes}'}

    by_class_session = defaultdict(lambda: defaultdict(list))
    for index, (label, group) in enumerate(zip(y, groups)):
        by_class_session[label][group].append(index)
    missing_sessions = [label for label in classes if len(by_class_session[label]) < 2]
    if missing_sessions:
        return {'error': 'سجّل كل كلمة في جلستين منفصلتين على الأقل؛ '
                         f'لا توجد جلستان لهذه الكلمات: {", ".join(missing_sessions)}'}

    rng = random.Random(42)
    train_indices, test_indices = [], []
    for label in classes:
        sessions = list(by_class_session[label].items())
        rng.shuffle(sessions)
        n_test = max(1, round(len(sessions) * float(test_size)))
        n_test = min(n_test, len(sessions) - 1)
        for session_index, (_, indices) in enumerate(sessions):
            (test_indices if session_index < n_test else train_indices).extend(indices)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    # Normalize each sensor using training sessions only to avoid test leakage.
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    scale = X_train.std(axis=(0, 1), keepdims=True)
    scale[scale < 1e-6] = 1.0
    X_train = (X_train - mean) / scale
    X_test = (X_test - mean) / scale

    class_to_index = {label: index for index, label in enumerate(classes)}
    y_train = np.asarray([class_to_index[label] for label in y_train], dtype=np.int32)
    y_test = np.asarray([class_to_index[label] for label in y_test], dtype=np.int32)

    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FEATURE_STEPS, len(CHANNELS))),
        tf.keras.layers.Conv1D(32, 5, padding='same', activation='relu'),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(64, 3, padding='same', activation='relu'),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(len(classes), activation='softmax'),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train,
              epochs=max(1, int(epochs)),
              batch_size=max(1, min(int(batch_size), len(X_train))),
              shuffle=True, verbose=0)

    probabilities = model.predict(X_test, verbose=0)
    accuracy = float((probabilities.argmax(axis=1) == y_test).mean())
    n_train_sessions = len({groups[i] for i in train_indices})
    n_test_sessions = len({groups[i] for i in test_indices})

    model_tmp = MODEL_PATH.with_name('signo_model.tmp.keras')
    model.save(model_tmp)
    model_tmp.replace(MODEL_PATH)
    metadata = {
        'classes': classes, 'acc': accuracy,
        'trained_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'n_train': len(X_train), 'n_test': len(X_test),
        'n_train_sessions': n_train_sessions,
        'n_test_sessions': n_test_sessions,
        'feature_version': FEATURE_VERSION,
        'feature_steps': FEATURE_STEPS, 'channels': CHANNELS,
        'mean': mean.reshape(-1).tolist(),
        'scale': scale.reshape(-1).tolist(),
    }
    meta_tmp = MODEL_META_PATH.with_suffix('.tmp')
    with open(meta_tmp, 'wb') as f:
        pickle.dump(metadata, f)
    meta_tmp.replace(MODEL_META_PATH)
    return {'acc': accuracy, 'n_train': len(X_train), 'n_test': len(X_test),
            'n_train_sessions': n_train_sessions,
            'n_test_sessions': n_test_sessions,
            'classes': classes}


def load_model():
    if not MODEL_PATH.exists() or not MODEL_META_PATH.exists():
        return None
    try:
        import tensorflow as tf
        with open(MODEL_META_PATH, 'rb') as f:
            metadata = pickle.load(f)
        if metadata.get('feature_version') != FEATURE_VERSION:
            return None
        metadata['model'] = tf.keras.models.load_model(MODEL_PATH, compile=False)
        return metadata
    except Exception as e:
        print(f'[model] {e}', flush=True)
        return None


# ═══════════════════════════════════════════════════════════
# الواجهة
# ═══════════════════════════════════════════════════════════
def build():
    refs = {}
    st = {'recording': False, 'predicting': False}
    refs['st'] = st

    ui.label('02').classes('page-number')
    ui.label(TITLE).classes('page-title')
    ui.element('div').classes('divider')
    ui.label(DESC).classes('hint-box')

    # ─── حالة الاتصال ───
    with ui.element('div').classes('ai-status'):
        with ui.element('div').classes('ai-status-row'):
            ui.icon('sensors').classes('ai-status-icon')
            ui.label('اتصال الحساسات').classes('ai-status-label')
            refs['conn_dot'] = ui.element('div').classes('mqtt-dot wait')
            refs['conn_lbl'] = ui.label('جارٍ الاتصال...').classes('ai-status-value')

    # ═══════════════════════════════════════════════════════
    # 1) جمع البيانات
    # ═══════════════════════════════════════════════════════
    with ui.element('div').classes('ai-section'):
        with ui.element('div').classes('ai-section-head'):
            ui.label('1 · جمع البيانات').classes('ai-section-title')
            ui.label('Record').classes('ai-section-tag')

        with ui.element('div').classes('ai-form'):
            with ui.element('div').classes('ai-field'):
                ui.label('اسم الحركة (الكلمة)').classes('ai-label')
                label_input = ui.input(placeholder='مثال: شكراً، نعم، مرحباً...') \
                    .props('borderless').classes('ai-input')

            with ui.element('div').classes('ai-field-row'):
                with ui.element('div').classes('ai-number-wrap'):
                    ui.label('المدة').classes('ai-label')
                    dur_in = ui.number(value=3.0, min=0.5, max=60, step=0.5,
                                       format='%.1f').props('borderless dense') \
                        .classes('ai-number')
                    ui.label('ث').classes('ai-unit')

                with ui.element('div').classes('ai-number-wrap'):
                    ui.label('التكرارات').classes('ai-label')
                    rep_in = ui.number(value=5, min=1, max=100, step=1,
                                       format='%d').props('borderless dense') \
                        .classes('ai-number')
                    ui.label('مرة').classes('ai-unit')

        with ui.element('div').classes('ai-actions-row'):
            rec_btn = ui.button('بدء التسجيل', icon='fiber_manual_record') \
                .props('flat no-caps').classes('ai-rec-btn')
            rec_status = ui.label('').classes('ai-rec-status')

        async def start_recording():
            label = (label_input.value or '').strip()
            if not label:
                ui.notify('اكتب اسم الحركة أولاً', type='negative')
                return
            if st['recording']:
                return
            if not mqtt_client.STATE.get('connected'):
                ui.notify('MQTT غير متصل', type='negative')
                return

            duration = float(dur_in.value or 3.0)
            repeats  = int(rep_in.value or 5)
            if duration < 0.5:
                ui.notify('المدة 0.5 ث على الأقل', type='warning'); return
            if repeats < 1:
                ui.notify('التكرارات 1 على الأقل', type='warning'); return

            st['recording'] = True
            rec_btn.disable()
            rec_status.text = 'جارٍ التسجيل...'
            rec_status.classes(add='rec-active')

            session_id = uuid.uuid4().hex
            try:
                saved_count = 0
                for i in range(repeats):
                    rec_status.text = f'العينة {i+1}/{repeats}...'
                    samples = []
                    last_packet = None
                    t0 = time.time()
                    while time.time() - t0 < duration:
                        latest = mqtt_client.STATE.get('latest')
                        # لا تكرر الحزمة نفسها إذا توقفت البيانات أو تباطأت.
                        if latest is not None and latest is not last_packet:
                            samples.append(dict(latest))
                            last_packet = latest
                        await asyncio.sleep(0.025)
                    if len(samples) >= 3:
                        save_sample(label, samples, session_id)
                        saved_count += 1
                    if i < repeats - 1:
                        rec_status.text = f'انتظر... {i+1}/{repeats}'
                        await asyncio.sleep(0.8)
                if saved_count:
                    rec_status.text = f'✓ حُفظت {saved_count} من {repeats} عينة لـ «{label}»'
                    rec_status.classes(add='ok')
                    ui.notify(f'حُفظت {saved_count} من {repeats} عينة لـ «{label}»',
                              type='positive' if saved_count == repeats else 'warning',
                              position='top')
                    # احتفظ باسم الحركة في الحقل لتسهيل تسجيل عينات إضافية.
                    gestures_view.refresh()
                else:
                    rec_status.text = 'لم تُحفظ عينات؛ تحقق من وصول قراءات جديدة من القفاز.'
                    rec_status.classes(add='err')
                    ui.notify('لم تصل قراءات كافية لحفظ عينة',
                              type='negative', position='top')
            except Exception as e:
                rec_status.text = f'خطأ: {e}'
                rec_status.classes(add='err')
                print(f'[record] {e}', flush=True)
            finally:
                st['recording'] = False
                rec_btn.enable()
                rec_status.classes(remove='rec-active')

        rec_btn.on_click(start_recording)

    # ═══════════════════════════════════════════════════════
    # 2) الحركات المسجلة
    # ═══════════════════════════════════════════════════════
    with ui.element('div').classes('ai-section'):
        with ui.element('div').classes('ai-section-head'):
            ui.label('2 · الحركات المسجلة').classes('ai-section-title')
            ui.label('Dataset').classes('ai-section-tag')

        @ui.refreshable
        def gestures_view():
            gestures = list_gestures()
            if not gestures:
                with ui.column().classes('ai-empty'):
                    ui.icon('inbox').classes('ai-empty-icon')
                    ui.label('لا توجد بيانات').classes('ai-empty-title')
                    ui.label('سجّل حركتك الأولى').classes('ai-empty-hint')
                return
            total = sum(gestures.values())
            with ui.element('div').classes('ai-stats'):
                ui.label(f'{len(gestures)} حركة · {total} عينة') \
                    .classes('ai-stats-text')
            for label, count in gestures.items():
                with ui.element('div').classes('ai-gesture-row'):
                    ui.icon('gesture').classes('ai-gesture-icon')
                    ui.label(label).classes('ai-gesture-name')
                    ui.label(f'{count}').classes('ai-gesture-count')

                    def make_del(l=label):
                        def _del():
                            n = delete_gesture(l)
                            ui.notify(f'حُذف {n} عينة', type='warning', position='top')
                            gestures_view.refresh()
                        return _del

                    ui.button(icon='delete', on_click=make_del()) \
                        .props('flat dense round size=sm').classes('ai-gesture-del')

        gestures_view()

    # ═══════════════════════════════════════════════════════
    # 3) التدريب
    # ═══════════════════════════════════════════════════════
    with ui.element('div').classes('ai-section'):
        with ui.element('div').classes('ai-section-head'):
            ui.label('3 · تدريب النموذج').classes('ai-section-title')
            ui.label('Train').classes('ai-section-tag')

        with ui.element('div').classes('ai-form'):
            with ui.element('div').classes('ai-field-row'):
                with ui.element('div').classes('ai-number-wrap'):
                    ui.label('دورات التدريب').classes('ai-label')
                    epochs_in = ui.number(value=80, min=10, max=300, step=10,
                                         format='%d').props('borderless dense') \
                        .classes('ai-number')
                    ui.label('epoch').classes('ai-unit')

                with ui.element('div').classes('ai-number-wrap'):
                    ui.label('حجم الدفعة').classes('ai-label')
                    batch_in = ui.number(value=16, min=4, max=64, step=4,
                                         format='%d').props('borderless dense') \
                        .classes('ai-number')
                    ui.label('عينة/دفعة').classes('ai-unit')

                with ui.element('div').classes('ai-number-wrap'):
                    ui.label('نسبة الاختبار').classes('ai-label')
                    test_in = ui.number(value=0.2, min=0.05, max=0.5,
                                        step=0.05, format='%.2f') \
                        .props('borderless dense').classes('ai-number')
                    ui.label('0-1').classes('ai-unit')

        with ui.element('div').classes('ai-actions-row'):
            train_btn = ui.button('تدريب النموذج', icon='school') \
                .props('flat no-caps').classes('ai-train-btn')
            train_status = ui.label('').classes('ai-train-status')

        async def do_train():
            train_btn.disable()
            train_status.text = 'جارٍ التدريب...'
            train_status.classes(remove='ok err')
            try:
                result = await asyncio.to_thread(
                    train_model,
                    int(epochs_in.value or 80),
                    int(batch_in.value or 16),
                    float(test_in.value or 0.2),
                )
                if 'error' in result:
                    train_status.text = f'✗ {result["error"]}'
                    train_status.classes(add='err')
                    ui.notify(result['error'], type='negative', position='top')
                else:
                    pct = result['acc'] * 100
                    train_status.text = (
                        f'✓ {pct:.1f}% · تدريب {result["n_train"]} · '
                        f'اختبار جلسات جديدة {result["n_test"]} · '
                        f'{len(result["classes"])} فئات'
                    )
                    train_status.classes(add='ok')
                    ui.notify(f'اكتمل — دقة {pct:.1f}%',
                              type='positive', position='top')
                    bundle = load_model()
                    if bundle:
                        live_status.text = (
                            f'النموذج جاهز · دقة {bundle["acc"]*100:.1f}% · '
                            f'فئات: {", ".join(bundle["classes"])}'
                        )
            except Exception as e:
                train_status.text = f'✗ {e}'
                train_status.classes(add='err')
                print(f'[train] {e}', flush=True)
            finally:
                train_btn.enable()

        train_btn.on_click(do_train)

    # ═══════════════════════════════════════════════════════
    # 4) التنبؤ الحيّ
    # ═══════════════════════════════════════════════════════
    with ui.element('div').classes('ai-section'):
        with ui.element('div').classes('ai-section-head'):
            ui.label('4 · التنبؤ الحيّ').classes('ai-section-title')
            ui.label('Live').classes('ai-section-tag')

        with ui.element('div').classes('ai-live'):
            pred_lbl = ui.label('—').classes('ai-live-pred')

            with ui.element('div').classes('ai-live-actions'):
                live_btn = ui.button('بدء المراقبة', icon='play_arrow') \
                    .props('flat no-caps').classes('ai-live-btn')

                ui.button('نطق مجدداً', icon='volume_up',
                          on_click=lambda: audio.speak(pred_lbl.text)
                            if pred_lbl.text and pred_lbl.text != '—' else None) \
                    .props('flat no-caps').classes('ai-live-btn-2')

                ui.button('إيقاف', icon='stop',
                          on_click=lambda: st.update(predicting=False)) \
                    .props('flat no-caps').classes('ai-live-btn-2')

            live_status = ui.label('').classes('ai-live-status')

        async def prediction_loop():
            bundle = load_model()
            if not bundle:
                live_status.text = 'لا يوجد نموذج حديث؛ سجّل البيانات ودرّب من جديد.'
                return
            import numpy as np
            model = bundle['model']
            target_samples = max(24, round(SEQUENCE_SECONDS * 40))
            samples = deque(maxlen=target_samples)
            votes = deque(maxlen=3)
            last_packet = None
            last_prediction_at = 0.0
            spoken_label = None

            while st['predicting']:
                latest = mqtt_client.STATE.get('latest')
                if latest is not None and latest is not last_packet:
                    samples.append(dict(latest))
                    last_packet = latest

                now = time.monotonic()
                if len(samples) == target_samples and now - last_prediction_at >= 0.2:
                    last_prediction_at = now
                    try:
                        sequence = np.asarray(extract_sequence(list(samples)), dtype=np.float32)
                        mean = np.asarray(bundle['mean'], dtype=np.float32)
                        scale = np.asarray(bundle['scale'], dtype=np.float32)
                        sequence = ((sequence - mean) / scale)[None, ...]
                        probabilities = model.predict(sequence, verbose=0)[0]
                        best_index = int(probabilities.argmax())
                        prediction = str(bundle['classes'][best_index])
                        confidence = float(probabilities[best_index])

                        if confidence < 0.60:
                            votes.clear()
                            spoken_label = None
                            pred_lbl.text = '—'
                            live_status.text = f'إشارة غير واضحة · الثقة {confidence*100:.0f}%'
                        else:
                            votes.append(prediction)
                            stable_label = (prediction if len(votes) == 3 and
                                            Counter(votes)[prediction] >= 2 else None)
                            if stable_label:
                                pred_lbl.text = stable_label
                                live_status.text = (
                                    f'إشارة مستقرة · ثقة {confidence*100:.0f}% · '
                                    f'{len(samples)} إطار'
                                )
                                if stable_label != spoken_label:
                                    audio.speak_prediction(stable_label)
                                    spoken_label = stable_label
                            else:
                                live_status.text = 'جارٍ تثبيت التعرّف...'
                    except Exception as e:
                        live_status.text = f'خطأ: {e}'
                        print(f'[predict] {e}', flush=True)
                        await asyncio.sleep(0.2)
                        continue
                await asyncio.sleep(0.025)

        async def start_prediction():
            if st['predicting']:
                return
            if not load_model():
                ui.notify('درّب النموذج أولاً', type='warning', position='top')
                return
            st['predicting'] = True
            live_btn.disable()
            live_status.text = 'جارٍ المراقبة...'
            try:
                await prediction_loop()
            finally:
                st['predicting'] = False
                live_btn.enable()
                live_status.text = 'متوقف'

        live_btn.on_click(start_prediction)

    # تهيئة
    bundle = load_model()
    if bundle:
        live_status.text = (
            f'النموذج جاهز · دقة {bundle["acc"]*100:.1f}% · '
            f'فئات: {", ".join(bundle["classes"])}'
        )

    return refs


async def refresh(refs):
    if not refs:
        return
    try:
        s = mqtt_client.STATE
        dot = refs.get('conn_dot')
        if dot is not None:
            dot.classes(remove='on off wait warn')
            if s.get('connected'):
                dot.classes(add='on')
                refs['conn_lbl'].text = f'متصل · {s.get("total", 0)} حزمة'
            elif 'فشل' in s.get('reason', '') or 'انقطع' in s.get('reason', ''):
                dot.classes(add='off')
                refs['conn_lbl'].text = s.get('reason', 'غير متصل')
            else:
                dot.classes(add='wait')
                refs['conn_lbl'].text = s.get('reason', 'جارٍ الاتصال...')
    except Exception as e:
        print(f'[ai refresh] {e}', flush=True)


def on_enter():
    pass