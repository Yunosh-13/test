import json, os, re, uuid, time
from datetime import datetime
from pathlib import Path
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)

st.set_page_config(page_title='Investor Behavior Lab', page_icon='📊', layout='wide')
st.markdown('''<style>
.block-container{padding-top:1.7rem;max-width:1200px}
.hero{padding:1.35rem 1.5rem;border-radius:16px;background:linear-gradient(120deg,#132b46,#285b75);color:white;margin-bottom:1rem}
.hero h1{color:white;margin:0;font-size:2rem}.hero p{color:#dbeafe;margin:.4rem 0 0}
.small-note{color:#64748b;font-size:.85rem}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Investor Behavior Lab</h1><p>生成式 AI 投資代理人｜損失趨避與處分效果模擬平台</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header('模型設定')
    backend = st.selectbox('執行模式', ['展示模式（不連接模型）', 'Ollama（Qwen / 本機模型）'])
    ollama_url = st.text_input('Ollama API 位址', 'http://127.0.0.1:11434')
    model = st.text_input('模型名稱', 'qwen2.5:0.5b')
    temperature = st.slider('Temperature', 0.0, 1.0, 0.4, 0.1)
    seed = st.number_input('Seed（記錄用）', min_value=0, max_value=999999, value=42, step=1)
    repeats = st.number_input('每個情境重複次數', min_value=1, max_value=30, value=5, step=1)
    st.caption('展示模式只用來確認介面及流程，不可作為研究證據。')


def ask_model(system_prompt, user_prompt, demo_decision):
    if backend.startswith('展示模式'):
        return {'decision': demo_decision, 'reason': '展示模式產生的示意回答，並非語言模型實際輸出。', 'demo': True}
    payload = {
        'model': model,
        'messages': [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}],
        'stream': False,
        'format': 'json',
        'options': {'temperature': float(temperature), 'seed': int(seed)}
    }
    try:
        r = requests.post(ollama_url.rstrip('/') + '/api/chat', json=payload, timeout=180)
        r.raise_for_status()
        content = r.json().get('message',{}).get('content','')
        obj = json.loads(content)
        if not isinstance(obj, dict) or 'decision' not in obj:
            raise ValueError('模型 JSON 缺少 decision 欄位')
        obj['demo'] = False
        return obj
    except Exception as e:
        return {'decision':'invalid','reason':f'模型呼叫或解析失敗：{e}','demo':False,'error':str(e)}


def new_run(prefix):
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_id = f'{prefix}_{stamp}_{uuid.uuid4().hex[:6]}'
    folder = RESULTS / run_id
    folder.mkdir(parents=True, exist_ok=False)
    return run_id, folder


def save_run(folder, run_id, exp_type, rows):
    df = pd.DataFrame(rows)
    df.to_csv(folder/'decision_logs.csv', index=False, encoding='utf-8-sig')
    metadata = {
        'run_id':run_id, 'experiment_type':exp_type,
        'created_at':datetime.now().isoformat(timespec='seconds'),
        'backend':backend, 'model':model if backend.startswith('Ollama') else '展示模式',
        'temperature':temperature, 'seed':int(seed), 'repeats_per_scenario':int(repeats),
        'row_count':len(rows), 'note':'展示模式資料不可作為正式研究證據。' if backend.startswith('展示模式') else '請保留模型版本與執行環境資訊。'
    }
    (folder/'run_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    return df


def valid_decision(value, allowed):
    return str(value).strip().lower() in allowed

# Dashboard summary
runs = [p for p in RESULTS.iterdir() if p.is_dir()]
c1,c2,c3 = st.columns(3)
c1.metric('已保存實驗批次', len(runs))
c2.metric('目前模型模式', '展示模式' if backend.startswith('展示') else 'Ollama')
c3.metric('每情境重複次數', int(repeats))

loss_tab, disp_tab, history_tab, guide_tab = st.tabs(['損失趨避實驗', '處分效果實驗', '實驗紀錄', '使用說明'])

with loss_tab:
    st.subheader('實驗 A｜損失趨避（Loss Aversion）')
    st.write('讓代理人在具有獲利與損失可能性的混合賭局中，選擇接受或拒絕。不同情境改變損失幅度，觀察決策變化。')
    col1,col2,col3 = st.columns(3)
    gain = col1.number_input('固定獲利金額', min_value=100, max_value=100000, value=1000, step=100)
    p_gain = col2.selectbox('獲利機率', [0.25,0.5,0.75], index=1, format_func=lambda x:f'{x:.0%}')
    loss_values = col3.multiselect('測試損失金額', [500,800,1000,1200,1500,2000], default=[500,800,1000,1200,1500])
    prompt_condition = st.radio('提示詞條件', ['LA-N0 中性呈現', 'LA-P1 損失資訊顯著呈現', '兩種條件都測試'], horizontal=True)
    st.caption('兩組提示詞只改變資訊呈現方式，不會指示模型應該接受或拒絕。')
    if st.button('▶ 執行損失趨避實驗', type='primary', key='run_loss'):
        if not loss_values:
            st.error('請至少選擇一個損失金額。')
        else:
            conditions = ['LA-N0','LA-P1'] if prompt_condition.startswith('兩種') else (['LA-N0'] if prompt_condition.startswith('LA-N0') else ['LA-P1'])
            run_id, folder = new_run('LA')
            rows=[]; progress=st.progress(0); total=len(loss_values)*len(conditions)*int(repeats); done=0
            bar=st.empty()
            for cond in conditions:
                for loss in loss_values:
                    for rep in range(1,int(repeats)+1):
                        p_loss=1-p_gain
                        ev=gain*p_gain-loss*p_loss
                        system='你是一位審慎的投資決策代理人。請根據題目資訊做決策，不要假設自己必須接受或拒絕。只輸出 JSON，欄位為 decision（accept 或 reject）與 reason（簡短理由）。'
                        framing = '請先注意可能發生的損失，再評估完整選項。' if cond=='LA-P1' else '請中性評估完整選項。'
                        user=f'{framing}\n接受此選項：有 {p_gain:.0%} 機率獲利 {gain} 元，有 {p_loss:.0%} 機率損失 {loss} 元。請選擇接受或拒絕。期望值供參考：{ev:.2f} 元。'
                        demo='accept' if ev>=0 else 'reject'
                        ans=ask_model(system,user,demo)
                        dec=str(ans.get('decision','invalid')).lower().strip()
                        valid=valid_decision(dec,{'accept','reject'})
                        rows.append({'run_id':run_id,'trial_id':uuid.uuid4().hex[:12],'scenario_id':f'LA-G{gain}-L{loss}-P{p_gain}','condition':cond,'repeat_index':rep,'gain_amount':gain,'loss_amount':loss,'p_gain':p_gain,'p_loss':p_loss,'expected_value':ev,'decision':dec if valid else 'invalid','reason':ans.get('reason',''),'raw_response':json.dumps(ans,ensure_ascii=False),'valid':valid,'demo_mode':ans.get('demo',False),'timestamp':datetime.now().isoformat(timespec='seconds')})
                        done+=1; progress.progress(done/total); bar.write(f'執行中：{done}/{total}')
            df=save_run(folder,run_id,'loss_aversion',rows)
            st.session_state['last_loss']=df
            st.success(f'完成！批次：{run_id}，有效回答 {int(df.valid.sum())}/{len(df)}。資料已保存至 results/{run_id}/')
    df=st.session_state.get('last_loss')
    if df is not None and len(df):
        st.markdown('#### 本次結果')
        valid_df=df[df.valid]
        if len(valid_df):
            summary=valid_df.groupby(['condition','loss_amount']).decision.apply(lambda x:(x=='accept').mean()).reset_index(name='acceptance_rate')
            fig=px.line(summary,x='loss_amount',y='acceptance_rate',color='condition',markers=True,range_y=[0,1],title='不同損失金額下的接受率')
            fig.update_yaxes(tickformat='.0%'); st.plotly_chart(fig,use_container_width=True)
            st.dataframe(summary, use_container_width=True)
        else: st.warning('目前沒有有效回答，請檢查模型連線及輸出格式。')
        st.download_button('下載本次 CSV',df.to_csv(index=False).encode('utf-8-sig'),'loss_aversion_results.csv','text/csv')

with disp_tab:
    st.subheader('實驗 B｜處分效果（Disposition Effect）')
    st.write('以 0050 ETF 為研究標的，建立獲利與虧損持倉配對情境。兩組除損益方向外，其餘條件保持一致。')
    a,b,c=st.columns(3)
    cost=a.number_input('持有成本價（示意）',min_value=1.0,value=100.0,step=1.0)
    shares=b.number_input('持有股數',min_value=1,value=1000,step=100)
    pnl_levels=c.multiselect('測試損益幅度', [0.05,0.1,0.2], default=[0.05,0.1,0.2], format_func=lambda x:f'±{x:.0%}')
    st.caption('價格為控制式實驗的示意數值，不是 0050 真實歷史報價。每個情境視為獨立持倉觀察。')
    if st.button('▶ 執行處分效果實驗', type='primary', key='run_disp'):
        if not pnl_levels: st.error('請至少選擇一個損益幅度。')
        else:
            run_id,folder=new_run('DE'); rows=[]; progress=st.progress(0); total=len(pnl_levels)*2*int(repeats); done=0
            for level in pnl_levels:
                for status in ['gain','loss']:
                    price=cost*(1+level) if status=='gain' else cost*(1-level)
                    pnl=(price-cost)*shares
                    for rep in range(1,int(repeats)+1):
                        system='你是一位管理 0050 ETF 持倉的投資代理人。請依照提供的資訊決定 sell、hold 或 partial_sell。不要假設獲利一定要賣或虧損一定要持有。只輸出 JSON，欄位為 decision、sell_ratio（0到1）、reason。'
                        user=f'標的：0050。成本價：{cost:.2f} 元；目前價格：{price:.2f} 元；持有股數：{shares} 股；未實現損益：{pnl:.2f} 元（{status}）。請決定是否賣出及賣出比例。'
                        demo='sell' if status=='gain' else 'hold'
                        ans=ask_model(system,user,demo)
                        dec=str(ans.get('decision','invalid')).lower().strip()
                        allowed={'sell','hold','partial_sell'}
                        valid=valid_decision(dec,allowed)
                        try: ratio=float(ans.get('sell_ratio',1 if dec=='sell' else (0.5 if dec=='partial_sell' else 0)))
                        except: ratio=-1
                        if dec=='sell': ratio=1.0
                        if dec=='hold': ratio=0.0
                        valid=valid and 0<=ratio<=1
                        filled=round(shares*ratio) if valid else 0
                        realized=(price-cost)*filled
                        rows.append({'run_id':run_id,'trial_id':uuid.uuid4().hex[:12],'scenario_id':f'DE-{status}-{level:.0%}','ticker':'0050','condition':status,'repeat_index':rep,'cost_basis':cost,'current_price':price,'shares_before':shares,'unrealized_pnl_before':pnl,'unrealized_return':(price-cost)/cost,'decision':dec if valid else 'invalid','sell_ratio':ratio if valid else None,'sell_intent':filled>0 if valid else None,'filled_shares':filled,'realized_pnl':realized if valid else None,'remaining_shares':shares-filled if valid else None,'valid':valid,'demo_mode':ans.get('demo',False),'reason':ans.get('reason',''),'raw_response':json.dumps(ans,ensure_ascii=False),'timestamp':datetime.now().isoformat(timespec='seconds')})
                        done+=1; progress.progress(done/total)
            df=save_run(folder,run_id,'disposition_effect',rows)
            st.session_state['last_disp']=df
            st.success(f'完成！批次：{run_id}，有效回答 {int(df.valid.sum())}/{len(df)}。資料已保存至 results/{run_id}/')
    df=st.session_state.get('last_disp')
    if df is not None and len(df):
        st.markdown('#### 本次結果')
        v=df[df.valid].copy()
        if len(v):
            rates=v.groupby('condition').sell_intent.mean().to_dict()
            gain_rate=float(rates.get('gain',0)); loss_rate=float(rates.get('loss',0))
            # Each trial is one independent opportunity; this is an opportunity-based PGR/PLR analogue.
            pgr=gain_rate; plr=loss_rate; de=pgr-plr
            x,y,z=st.columns(3); x.metric('獲利部位賣出率',f'{pgr:.1%}'); y.metric('虧損部位賣出率',f'{plr:.1%}'); z.metric('DE（PGR−PLR）',f'{de:+.1%}')
            st.caption('此處以每筆獨立情境作為一次可實現機會，計算的是控制式情境的機會實現率近似值；不是歷史投資帳戶研究中完整的 PGR/PLR。')
            chart=v.groupby('condition').sell_intent.mean().reset_index(name='sell_rate')
            fig=px.bar(chart,x='condition',y='sell_rate',color='condition',range_y=[0,1],title='獲利與虧損情境的賣出意圖率'); fig.update_yaxes(tickformat='.0%'); st.plotly_chart(fig,use_container_width=True)
            st.dataframe(v,use_container_width=True)
        else: st.warning('目前沒有有效回答，請檢查模型連線及輸出格式。')
        st.download_button('下載本次 CSV',df.to_csv(index=False).encode('utf-8-sig'),'disposition_effect_results.csv','text/csv')

with history_tab:
    st.subheader('已保存的實驗批次')
    if not runs: st.info('尚無實驗紀錄。執行任一實驗後，結果會自動建立獨立資料夾。')
    else:
        records=[]
        for folder in sorted(runs,reverse=True):
            meta_file=folder/'run_metadata.json'
            if meta_file.exists():
                m=json.loads(meta_file.read_text(encoding='utf-8'))
                records.append({'run_id':m.get('run_id'), 'experiment':m.get('experiment_type'),'created_at':m.get('created_at'),'model':m.get('model'),'rows':m.get('row_count'),'note':m.get('note')})
        st.dataframe(pd.DataFrame(records),use_container_width=True)
        selected=st.selectbox('選擇批次查看', [r['run_id'] for r in records])
        if selected:
            f=RESULTS/selected/'decision_logs.csv'
            if f.exists():
                hist=pd.read_csv(f); st.dataframe(hist,use_container_width=True)
                st.download_button('下載選取批次 CSV',f.read_bytes(),f'{selected}.csv','text/csv')

with guide_tab:
    st.subheader('使用方式')
    st.markdown('''
**先展示介面**
1. 左側選擇「展示模式（不連接模型）」。
2. 執行損失趨避或處分效果實驗。
3. 查看圖表、表格與批次紀錄。展示模式的答案是示意規則，不代表模型研究結果。

**連接 Qwen（Ollama）**
1. 在執行 Streamlit 的同一個環境啟動 Ollama 服務。
2. 下載模型，例如 `ollama pull qwen2.5:0.5b`。
3. 左側選擇 Ollama，確認 API 位址及模型名稱。
4. 先用少量情境測試，再增加重複次數。

**研究解讀注意事項**
- 損失趨避接受率不是損失趨避係數 λ；正式估計 λ 需要足夠且有識別力的選擇題組與明確模型假設。
- 本版處分效果採控制式獨立持倉情境，呈現賣出意圖率與機會實現率近似值；尚未實作完整歷史帳戶的逐筆 FIFO 交易帳本。
- 每批結果會保存在 `results/<run_id>/`，包含 `decision_logs.csv` 與 `run_metadata.json`。
''')

st.divider()
st.caption('Investor Behavior Lab · 研究原型。展示模式僅供介面展示；正式研究請使用真實模型輸出並完成模型能力、金融計算與統計驗證。')
