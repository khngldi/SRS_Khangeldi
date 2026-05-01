import {
  Award,
  BarChart3,
  Camera,
  CheckCircle2,
  CircleAlert,
  Database,
  Leaf,
  Plus,
  Recycle,
  RefreshCw,
  ShieldCheck,
  Trophy,
  UploadCloud,
  UserRound,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import {
  addPoints,
  createUser,
  getApiBase,
  getHealth,
  getLeaderboard,
  getPoints,
  getPredictions,
  getStatistics,
  listUsers,
  predictWaste,
  reloadModel,
} from './api.js';

const navItems = [
  { id: 'upload', label: 'Загрузка', icon: UploadCloud },
  { id: 'profile', label: 'Профиль', icon: UserRound },
  { id: 'leaderboard', label: 'Рейтинг', icon: Trophy },
  { id: 'statistics', label: 'Статистика', icon: BarChart3 },
  { id: 'admin', label: 'Админ', icon: ShieldCheck },
];

const classOrder = ['plastic', 'paper', 'glass', 'metal', 'cardboard', 'organic', 'trash'];
const classLabels = {
  plastic: 'Пластик',
  paper: 'Бумага',
  glass: 'Стекло',
  metal: 'Металл',
  cardboard: 'Картон',
  organic: 'Органика',
  trash: 'Смешанные отходы',
};

function classLabel(name) {
  return classLabels[name] || name;
}

function sourceLabel(source) {
  const labels = {
    filename_fallback: 'Демо по имени файла',
    image_heuristic_fallback: 'Демо-эвристика',
    torch_mobilenet_v2: 'MobileNetV2',
    torch_resnet18: 'ResNet18',
    torch_vgg16: 'VGG16',
  };
  return labels[source] || source?.replaceAll('_', ' ') || '-';
}

function formatDate(value) {
  if (!value) return '';
  return new Intl.DateTimeFormat('ru-RU', {
    day: '2-digit',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  }).format(new Date(value));
}

function App() {
  const [page, setPage] = useState('upload');
  const [users, setUsers] = useState([]);
  const [currentUser, setCurrentUser] = useState(() => {
    const stored = localStorage.getItem('ecosort_user');
    return stored ? JSON.parse(stored) : null;
  });
  const [leaderboard, setLeaderboard] = useState([]);
  const [statistics, setStatistics] = useState(null);
  const [health, setHealth] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [error, setError] = useState('');

  async function refreshAll() {
    try {
      const [userList, leaders, stats, status, recent] = await Promise.all([
        listUsers(),
        getLeaderboard(),
        getStatistics(),
        getHealth(),
        getPredictions(),
      ]);
      setUsers(userList);
      setLeaderboard(leaders);
      setStatistics(stats);
      setHealth(status);
      setPredictions(recent);
      if (currentUser) {
        const updated = userList.find((item) => item.id === currentUser.id);
        if (updated) {
          setCurrentUser(updated);
          localStorage.setItem('ecosort_user', JSON.stringify(updated));
        }
      }
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    refreshAll();
  }, []);

  function selectUser(user) {
    setCurrentUser(user);
    localStorage.setItem('ecosort_user', JSON.stringify(user));
  }

  const activeTitle = navItems.find((item) => item.id === page)?.label || 'Загрузка';

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <Recycle size={24} />
          </div>
          <div>
            <strong>EcoSort AI</strong>
            <span>Сортировка отходов</span>
          </div>
        </div>

        <nav className="nav-list">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-button ${page === item.id ? 'active' : ''}`}
                onClick={() => setPage(item.id)}
                title={item.label}
              >
                <Icon size={19} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-status">
          <span className={health?.model?.ready ? 'status-dot ready' : 'status-dot'} />
          <div>
            <strong>{health?.model?.ready ? 'Модель готова' : 'Демо-режим'}</strong>
            <span>{health?.model?.architecture || 'mobilenet_v2'}</span>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <span className="eyebrow">ИИ + эко-баллы</span>
            <h1>{activeTitle}</h1>
          </div>
          <div className="topbar-actions">
            {currentUser ? (
              <div className="user-pill">
                <Award size={17} />
                <span>{currentUser.username}</span>
                <strong>{currentUser.points_total} баллов</strong>
              </div>
            ) : (
              <button className="ghost-button" onClick={() => setPage('profile')}>
                <UserRound size={17} />
                Профиль
              </button>
            )}
            <button className="icon-button" onClick={refreshAll} title="Обновить">
              <RefreshCw size={18} />
            </button>
          </div>
        </header>

        {error && (
          <div className="alert">
            <CircleAlert size={18} />
            <span>{error}</span>
          </div>
        )}

        {page === 'upload' && (
          <UploadPage
            currentUser={currentUser}
            onDone={refreshAll}
            onNeedProfile={() => setPage('profile')}
          />
        )}
        {page === 'profile' && (
          <ProfilePage
            users={users}
            currentUser={currentUser}
            onSelectUser={selectUser}
            onUserCreated={(user) => {
              selectUser(user);
              refreshAll();
            }}
          />
        )}
        {page === 'leaderboard' && <LeaderboardPage leaderboard={leaderboard} />}
        {page === 'statistics' && <StatisticsPage statistics={statistics} />}
        {page === 'admin' && (
          <AdminPage
            users={users}
            health={health}
            predictions={predictions}
            onRefresh={refreshAll}
          />
        )}
      </main>
    </div>
  );
}

function UploadPage({ currentUser, onDone, onNeedProfile }) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  function handleFileChange(event) {
    const selected = event.target.files?.[0];
    setFile(selected || null);
    setResult(null);
    setError('');
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(selected ? URL.createObjectURL(selected) : '');
  }

  async function submit(event) {
    event.preventDefault();
    if (!file) return;
    setLoading(true);
    setError('');
    try {
      const payload = await predictWaste(file, currentUser?.id);
      setResult(payload);
      await onDone();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="content-grid upload-grid">
      <form className="panel upload-panel" onSubmit={submit}>
        <div className="panel-title">
          <Camera size={20} />
          <h2>Фото отхода</h2>
        </div>
        <label className="dropzone">
          <input type="file" accept="image/*" onChange={handleFileChange} />
          {previewUrl ? (
            <img src={previewUrl} alt="Выбранное фото отхода" />
          ) : (
            <div className="dropzone-empty">
              <UploadCloud size={42} />
              <strong>Выберите фото</strong>
              <span>JPG, PNG, WEBP</span>
            </div>
          )}
        </label>
        <div className="upload-actions">
          <button className="primary-button" disabled={!file || loading} type="submit">
            <Recycle size={18} />
            {loading ? 'Анализируем' : 'Определить тип отхода'}
          </button>
          {!currentUser && (
            <button className="ghost-button" type="button" onClick={onNeedProfile}>
              <UserRound size={17} />
              Добавить профиль
            </button>
          )}
        </div>
        {error && <InlineError message={error} />}
      </form>

      <ResultPanel result={result} hasUser={Boolean(currentUser)} />
    </section>
  );
}

function ResultPanel({ result, hasUser }) {
  if (!result) {
    return (
      <section className="panel result-panel idle-state">
        <Leaf size={44} />
        <h2>Предпросмотр вознаграждения</h2>
        <div className="idle-metrics">
          <Metric label="Классы" value="7" />
          <Metric label="Баллы" value="3-15" />
          <Metric label="API" value="/predict" />
        </div>
      </section>
    );
  }

  return (
    <section className="panel result-panel">
      <div className="result-head">
        <div className="class-badge" style={{ background: result.color }}>
          {classLabel(result.class)}
        </div>
        <div>
          <span className="eyebrow">Уверенность</span>
          <h2>{result.confidence_percent}%</h2>
        </div>
      </div>
      <div className="confidence-track">
        <span style={{ width: `${Math.max(4, result.confidence_percent)}%`, background: result.color }} />
      </div>
      <div className="container-box">
        <CheckCircle2 size={22} />
        <div>
          <strong>{result.container}</strong>
          <p>{result.description}</p>
        </div>
      </div>
      <div className="result-stats">
        <Metric label="Начислено" value={`${result.eco_points_awarded} баллов`} />
        <Metric label="Всего" value={hasUser ? `${result.user_points_total} баллов` : '-'} />
        <Metric label="Источник" value={sourceLabel(result.model_source)} />
      </div>
      {result.warning && <InlineError message={result.warning} tone="warning" />}
    </section>
  );
}

function ProfilePage({ users, currentUser, onSelectUser, onUserCreated }) {
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [points, setPoints] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    async function loadPoints() {
      if (!currentUser) {
        setPoints(null);
        return;
      }
      try {
        setPoints(await getPoints(currentUser.id));
      } catch (err) {
        setError(err.message);
      }
    }
    loadPoints();
  }, [currentUser]);

  async function submit(event) {
    event.preventDefault();
    setError('');
    try {
      const created = await createUser({ username, email: email || null });
      setUsername('');
      setEmail('');
      onUserCreated(created);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <section className="content-grid profile-grid">
      <form className="panel" onSubmit={submit}>
        <div className="panel-title">
          <UserRound size={20} />
          <h2>Профиль</h2>
        </div>
        <label className="field">
          <span>Имя пользователя</span>
          <input value={username} onChange={(event) => setUsername(event.target.value)} required minLength={2} />
        </label>
        <label className="field">
          <span>Почта</span>
          <input value={email} onChange={(event) => setEmail(event.target.value)} type="email" />
        </label>
        <button className="primary-button" type="submit">
          <Plus size={18} />
          Создать профиль
        </button>
        {error && <InlineError message={error} />}
      </form>

      <section className="panel">
        <div className="panel-title">
          <Award size={20} />
          <h2>Эко-баллы</h2>
        </div>
        {currentUser ? (
          <>
            <div className="profile-hero">
              <strong>{currentUser.username}</strong>
              <span>{currentUser.points_total} баллов</span>
            </div>
            <div className="event-list">
              {(points?.events || []).map((event) => (
                <div className="event-row" key={event.id}>
                  <div>
                    <strong>{event.reason}</strong>
                    <span>{formatDate(event.created_at)}</span>
                  </div>
                  <b>+{event.points}</b>
                </div>
              ))}
            </div>
          </>
        ) : (
          <EmptyState icon={UserRound} text="Активный профиль не выбран" />
        )}
      </section>

      <section className="panel wide-panel">
        <div className="panel-title">
          <Database size={20} />
          <h2>Пользователи</h2>
        </div>
        <div className="user-grid">
          {users.map((user) => (
            <button
              className={`user-card ${currentUser?.id === user.id ? 'selected' : ''}`}
              key={user.id}
              onClick={() => onSelectUser(user)}
            >
              <span>{user.username}</span>
              <strong>{user.points_total} баллов</strong>
            </button>
          ))}
        </div>
      </section>
    </section>
  );
}

function LeaderboardPage({ leaderboard }) {
  return (
    <section className="panel">
      <div className="panel-title">
        <Trophy size={20} />
        <h2>Лучшие участники</h2>
      </div>
      <div className="leaderboard-list">
        {leaderboard.map((user, index) => (
          <div className="leader-row" key={user.id}>
            <div className="rank">{index + 1}</div>
            <div>
              <strong>{user.username}</strong>
              <span>{formatDate(user.created_at)}</span>
            </div>
            <b>{user.points_total} баллов</b>
          </div>
        ))}
      </div>
    </section>
  );
}

function StatisticsPage({ statistics }) {
  const maxCount = useMemo(() => {
    if (!statistics?.class_counts) return 1;
    return Math.max(1, ...Object.values(statistics.class_counts));
  }, [statistics]);

  if (!statistics) return <EmptyState icon={BarChart3} text="Статистика загружается" />;

  return (
    <section className="statistics-layout">
      <div className="metric-row">
        <Metric label="Распознавания" value={statistics.total_predictions} />
        <Metric label="Пользователи" value={statistics.total_users} />
        <Metric label="Эко-баллы" value={statistics.total_points} />
        <Metric label="Топ-класс" value={classLabel(statistics.top_class) || '-'} />
      </div>

      <section className="panel">
        <div className="panel-title">
          <BarChart3 size={20} />
          <h2>Распределение классов</h2>
        </div>
        <div className="bar-list">
          {classOrder.map((name) => {
            const count = statistics.class_counts?.[name] || 0;
            const guide = statistics.container_guide?.[name];
            return (
              <div className="bar-row" key={name}>
                <span>{classLabel(name)}</span>
                <div className="bar-track">
                  <i style={{ width: `${(count / maxCount) * 100}%`, background: guide?.color || '#2f80ed' }} />
                </div>
                <b>{count}</b>
              </div>
            );
          })}
        </div>
      </section>

      <section className="panel">
        <div className="panel-title">
          <Recycle size={20} />
          <h2>Контейнеры</h2>
        </div>
        <div className="guide-grid">
          {classOrder.map((name) => {
            const guide = statistics.container_guide?.[name];
            return (
              <div className="guide-item" key={name}>
                <span className="swatch" style={{ background: guide?.color }} />
                <div>
                  <strong>{classLabel(name)}</strong>
                  <span>{guide?.container}</span>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </section>
  );
}

function AdminPage({ users, health, predictions, onRefresh }) {
  const [selectedUser, setSelectedUser] = useState('');
  const [points, setPoints] = useState(25);
  const [reason, setReason] = useState('Бонус за экологическую активность');
  const [message, setMessage] = useState('');

  async function handleReload() {
    const status = await reloadModel();
    setMessage(status.ready ? 'Модель перезагружена' : 'Файл модели не найден');
    await onRefresh();
  }

  async function submitPoints(event) {
    event.preventDefault();
    if (!selectedUser) return;
    await addPoints({
      user_id: Number(selectedUser),
      points: Number(points),
      reason,
      waste_class: null,
    });
    setMessage('Баллы начислены');
    await onRefresh();
  }

  return (
    <section className="content-grid admin-grid">
      <section className="panel">
        <div className="panel-title">
          <ShieldCheck size={20} />
          <h2>Модель</h2>
        </div>
        <div className="model-box">
          <span className={health?.model?.ready ? 'status-dot ready' : 'status-dot'} />
          <div>
            <strong>{health?.model?.ready ? 'Загружена' : 'Демо-режим'}</strong>
            <span>{health?.model?.model_path}</span>
          </div>
        </div>
        <button className="primary-button" onClick={handleReload}>
          <RefreshCw size={18} />
          Перезагрузить модель
        </button>
        <div className="api-line">
          <Database size={17} />
          <span>{getApiBase()}</span>
        </div>
        {message && <InlineError message={message} tone="ok" />}
      </section>

      <form className="panel" onSubmit={submitPoints}>
        <div className="panel-title">
          <Plus size={20} />
          <h2>Ручное начисление</h2>
        </div>
        <label className="field">
          <span>Пользователь</span>
          <select value={selectedUser} onChange={(event) => setSelectedUser(event.target.value)} required>
            <option value="">Выберите пользователя</option>
            {users.map((user) => (
              <option key={user.id} value={user.id}>
                {user.username}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Баллы</span>
          <input type="number" min="1" max="500" value={points} onChange={(event) => setPoints(event.target.value)} />
        </label>
        <label className="field">
          <span>Причина</span>
          <input value={reason} onChange={(event) => setReason(event.target.value)} />
        </label>
        <button className="primary-button" type="submit">
          <Award size={18} />
          Начислить
        </button>
      </form>

      <section className="panel wide-panel">
        <div className="panel-title">
          <Database size={20} />
          <h2>Последние распознавания</h2>
        </div>
        <div className="prediction-table">
          {predictions.map((item) => (
            <div className="prediction-row" key={item.id}>
              <span>{classLabel(item.predicted_class)}</span>
              <b>{Math.round(item.confidence * 100)}%</b>
              <em>{sourceLabel(item.model_source)}</em>
              <time>{formatDate(item.created_at)}</time>
            </div>
          ))}
        </div>
      </section>
    </section>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function InlineError({ message, tone = 'error' }) {
  return (
    <div className={`inline-message ${tone}`}>
      {tone === 'ok' ? <CheckCircle2 size={16} /> : <CircleAlert size={16} />}
      <span>{message}</span>
    </div>
  );
}

function EmptyState({ icon: Icon, text }) {
  return (
    <div className="empty-state">
      <Icon size={38} />
      <span>{text}</span>
    </div>
  );
}

export default App;
