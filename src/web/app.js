let csrf = '';
let state = null;
let busy = false;
const dataset = 'synthetic';
const el = id => document.getElementById(id);

function notice(text, error=false) {
  el('notice').textContent = text;
  el('notice').className = error ? 'error' : '';
  el('notice').hidden = false;
}

async function request(path, body) {
  if(body !== undefined) body = {...body, dataset};
  const response = await fetch(path, body === undefined ? {} : {
    method:'POST', headers:{'Content-Type':'application/json','X-CSRF-Token':csrf}, body:JSON.stringify(body)
  });
  const data = await response.json();
  if(!response.ok) throw new Error(data.error || 'Хүсэлт амжилтгүй боллоо');
  return data;
}

function buttons() {
  document.querySelectorAll('button').forEach(button => button.disabled = busy);
  el('train').disabled = busy || !state?.can_train;
  el('predict-button').disabled = busy || !state?.model;
  el('message-form').querySelectorAll('input, textarea, button').forEach(input => input.disabled = busy || state?.provenance === 'synthetic');
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatMetrics(name, result) {
  return `${name} · ${result.n} SMS · Accuracy ${formatPercent(result.accuracy)} · Precision ${formatPercent(result.precision)} · Recall ${formatPercent(result.recall)} · F1 ${formatPercent(result.f1)}`;
}

function showPrediction(element, name, label) {
  element.textContent = `${name} · ${label === 'spam' ? 'Спам (spam)' : 'Энгийн (ham)'}`;
  element.classList.toggle('spam', label === 'spam');
  element.classList.toggle('ham', label === 'ham');
}

async function refresh() {
  state = await request('/api/state?dataset='+encodeURIComponent(dataset));
  csrf = state.token;
  const synthetic = state.provenance === 'synthetic';
  el('storage').textContent = synthetic ? 'Өгөгдөл: data/training_sms_600.csv · Загварууд: results/training-ui/' : 'Өгөгдөл: data/private/real_sms.csv · Загварууд: results/private-ui/';
  el('total').textContent = state.total;
  el('ham-count').textContent = state.counts.ham;
  el('spam-count').textContent = state.counts.spam;
  el('readiness').textContent = !state.can_train ? 'Эхлээд spam, ham тус бүр нэгээс доошгүй SMS оруулна.' :
    state.can_evaluate ? 'Сургах болон тусдаа train/dev/test үнэлгээ хийхэд бэлэн.' :
    `Жижиг өгөгдлөөр сургаж болно. Үнэлгээ хийхэд ангилал бүр 7 өөр бүлэгтэй болно. Одоо: ham ${state.groups.ham}, spam ${state.groups.spam} бүлэг.`;
  const model = state.model;
  el('model-state').textContent = model ? `${model.n} SMS-ээр сургасан · ${new Date(model.trained_at).toLocaleString('mn-MN',{timeZone:'Asia/Ulaanbaatar'})} (УБ) · alpha ${model.alpha}` +
    (synthetic ? ' · Зохиомол сургалтын жишээ' : '') +
    (state.needs_retrain ? ' · Шинэ өгөгдөл нэмэгдсэн. Дахин сургана уу.' : '') : 'Загвар хараахан сураагүй.';
  el('evaluation').hidden = !model?.evaluation;
  if(model?.evaluation) {
    el('metrics').textContent = formatMetrics('Multinomial Naive Bayes', model.evaluation.test);
    const ruleMetrics = model.evaluation.rule_based_test;
    el('rule-metrics').textContent = ruleMetrics
      ? formatMetrics('Дүрэмд суурилсан шүүгч', ruleMetrics)
      : 'Хоёр аргын үнэлгээг харахын тулд «Дахин сургах» дарна уу.';
  }
  const tbody = el('messages');
  tbody.replaceChildren();
  for(const row of state.messages) {
    const tr = document.createElement('tr');
    for(const [index, value] of [row.label, row.text, row.group_id].entries()) {
      const td = document.createElement('td'); td.textContent = value;
      if(index===0) td.className = row.label;
      tr.append(td);
    }
    tbody.append(tr);
  }
  if(!state.messages.length) {
    const tr = document.createElement('tr'), td = document.createElement('td');
    td.colSpan=3; td.textContent='Бодит SMS хараахан нэмээгүй байна.'; tr.append(td); tbody.append(tr);
  }
  buttons();
}

async function action(work) {
  busy=true; buttons();
  try { await work(); await refresh(); }
  catch(error) { notice(error.message,true); }
  finally { busy=false; buttons(); }
}

el('message-form').addEventListener('submit', event => {
  event.preventDefault();
  action(async () => {
    const form = new FormData(event.target);
    const data = await request('/api/messages',{text:form.get('text'),label:form.get('label'),group_id:form.get('group_id'),reviewed:form.get('reviewed')==='on'});
    event.target.reset();
    notice(`Хадгаллаа (${data.result.label}): ${data.result.text}`);
  });
});
el('train').addEventListener('click', () => action(async () => {
  notice('Загварыг сургаж байна…');
  const data = await request('/api/train',{});
  notice(`${data.result.n} SMS-ээр шинэ загвар сургалаа.` + (!data.result.evaluation ? ' Өгөгдөл бага тул accuracy/F1 тооцоогүй.' : ' Тусдаа хуваарилалтын үнэлгээ бэлэн.'));
}));
el('predict-form').addEventListener('submit', event => {
  event.preventDefault();
  action(async () => {
    const data = await request('/api/predict',{text:el('predict-text').value});
    showPrediction(el('prediction'), 'Multinomial Naive Bayes', data.result.label);
    const probabilities = data.result.model_probabilities_uncalibrated;
    el('prediction-detail').textContent = probabilities
      ? `Загварын магадлал · Спам ${formatPercent(probabilities.spam)} · Энгийн ${formatPercent(probabilities.ham)}`
      : 'Магадлал харахын тулд серверээ дахин асаана уу.';
    const rule = data.result.rule_based;
    if (rule) {
      showPrediction(el('rule-prediction'), 'Дүрэмд суурилсан шүүгч', rule.label);
      const matched = rule.matched_conditions;
      const total = rule.total_conditions;
      el('rule-match').textContent = total > 0
        ? `Дүрмийн нөхцөл таарсан · ${formatPercent(matched / total)} (${matched}/${total})`
        : '';
      el('rule-explanation').textContent = rule.reason;
    } else {
      el('rule-prediction').textContent = '';
      el('rule-match').textContent = '';
      el('rule-explanation').textContent = 'Дүрмийн үр дүнг харахын тулд серверээ дахин асаана уу.';
    }
  });
});
el('refresh').addEventListener('click',()=>action(async()=>{}));
refresh().catch(error=>notice(error.message,true));
