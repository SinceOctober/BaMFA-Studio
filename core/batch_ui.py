"""Streamlit controls for transactional resolved parameter editing."""
import pandas as pd
import streamlit as st

from . import batch_editor as batch
from .fingerprint import model_fingerprint


def batch_workspace(project, revision, commit):
    with st.expander('Batch editor · tables and CSV'):
        st.caption('Edit existing parameters by stable ID. Apply one table at a time. '
                   'No sampling is started; changed models retain previous results as stale.')
        labels = {'priors': 'Prior locations and SDs', 'observations': 'Observation values and status',
                  'noise': 'Fixed observation SDs'}
        table = st.selectbox('Parameter table', list(labels), format_func=labels.__getitem__,
                             key=f'batch-table-{revision}')
        rows = batch.table_rows(project, table)
        if table == 'priors':
            st.caption('Existing Normal and Truncated Normal priors only. Location is the distribution parameter before truncation; SD is not variance. Missing priors use the individual editor below.')
        elif table == 'observations':
            st.caption('Clear the numeric cell for a missing observation. Zero is a valid measured value. Status changes must preserve references from historical runs.')
        else:
            st.caption('A shared fixed SD appears once and affects all listed observation IDs. Hierarchical noise and balance SDs remain in the individual editor.')
        if not rows:
            st.info('No editable rows in this table.'); return
        fingerprint = model_fingerprint(project)
        columns = batch.COLUMNS[table]
        frame = pd.DataFrame(rows, columns=columns)
        for col in ('location', 'sd', 'value'):
            if col in frame:
                frame[col] = frame[col].astype(float)
        st.download_button('Export parameter CSV', batch.export_csv(project, table),
                           file_name=f'bamfa-{table}.csv', mime='text/csv', key=f'batch-export-{table}-{revision}')
        with st.form(f'batch-form-{table}-{revision}'):
            config = {col: st.column_config.NumberColumn(col, format='%.12g')
                      for col in ('location', 'sd', 'value') if col in columns}
            if table == 'observations':
                config['status'] = st.column_config.SelectboxColumn('status', options=['observed', 'missing', 'disabled'], required=True)
            edited = st.data_editor(frame, key=f'batch-editor-{table}-{revision}', num_rows='fixed',
                                    hide_index=True, use_container_width=True,
                                    disabled=[col for col in columns if col not in batch.EDITABLE[table]],
                                    column_config=config)
            if st.form_submit_button('Validate and apply table', type='primary'):
                records = edited.astype(object).where(pd.notna(edited), None).to_dict('records')
                try:
                    candidate = batch.apply_table(project, table, records, expected_fingerprint=fingerprint)
                except (ValueError, TypeError, KeyError, OverflowError, NotImplementedError) as exc:
                    st.error(str(exc))
                else:
                    if candidate is project:
                        st.info('No parameter changes.')
                    else:
                        commit(candidate)
        st.caption('CSV import is a separate transaction. Export a new template after applying any changes.')
        upload = st.file_uploader('Import edited CSV', type=['csv'], key=f'batch-upload-{table}-{revision}')
        if upload is not None:
            try:
                imported = batch.read_csv(project, table, upload.getvalue())
                candidate = batch.apply_table(project, table, imported, expected_fingerprint=fingerprint)
            except (ValueError, TypeError, KeyError, OverflowError, NotImplementedError) as exc:
                st.error(str(exc))
            else:
                if candidate is project:
                    st.info('CSV is valid; no parameter changes.')
                else:
                    before = {r['id']: r for r in rows}
                    after = batch.table_rows(candidate, table)
                    changes = [{'ID': r['id'], 'Parameter': col, 'Before': str(before[r['id']][col]), 'After': str(r[col])}
                               for r in after for col in batch.EDITABLE[table] if r[col] != before[r['id']][col]]
                    st.success(f'Validated CSV: {len(changes)} changed cells. Nothing applied yet.')
                    st.dataframe(pd.DataFrame(changes), hide_index=True, use_container_width=True)
                    if st.button('Apply validated CSV', key=f'batch-apply-{table}-{revision}', type='primary'):
                        commit(candidate)
