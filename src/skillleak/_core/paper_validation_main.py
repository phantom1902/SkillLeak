"""Final SkillLeak method component; historical experiment entry points omitted."""
import _release_paths
import numpy as np
from balanced_skill_model import Branch, gallery_groups, retrieval
import interaction_context_channel as context
import interaction_observation_calibration as observation
import interaction_shared_attributes as common
from paper_validation_mechanism import COEFFICIENTS, Z
from payloadfree_model import combine
from run_interaction_coexecution_observation import corrected_view, teacher_model
from run_interaction_crosschannel import encode as encode_relation
from run_interaction_joint_classifier import NAMES, predict
from run_interaction_multivector import class_score, similarity, tokens
CHANNEL_WEIGHTS = dict(zip(NAMES, (0.24, 0.24, 0.12, 0.4)))

def member_inputs(artifact, context_artifact, data, indices):
    net, values = observation.restore(artifact, data, indices)
    ctx = Branch({'common': 6}, len(context_artifact['known']))
    ctx.load_state_dict(context_artifact['state'])
    view = {}
    for name, fields in common.FIELDS.items():
        columns = [common.ALL_FIELDS.index(i) for i in fields]
        view[name] = dict(flow=values['flow'][:, :, columns], native=values['native'][:, :, columns], flow_mask=values['flow_mask'], native_mask=values['native_mask'])
    view['context'] = context.representation(context_artifact['event'], data, indices)
    return (net, values, ctx, view)

def member_vectors(net, values, ctx, view, indices, kind):
    vectors = common.encode(net, values, indices, kind)
    vectors['context'] = context.encode(ctx, view['context'], indices, kind)
    return vectors

def member_tokens(net, ctx, view, indices, kind):
    branches = dict(net.branches, context=ctx)
    return {name: tokens(branches[name], view[name][kind], view[name][kind + '_mask'], indices, list(range(view[name][kind].shape[-1]))) for name in NAMES}

def zero_relation_group(view, group, kind):
    return dict(view, **{group: dict(view[group], **{kind: np.zeros_like(view[group][kind])})})

def encode_queries(bank, data, event_hist, *, omit_groups=()):
    """Encode PCAP-derived features once for all head and gallery conditions."""
    flow = np.asarray(data['flow_x'])
    mask = np.asarray(data['flow_mask'])
    n = len(flow)
    if not n or flow.shape != (n, 128, 115) or mask.shape != (n, 128) or (not np.isfinite(flow).all()) or (not mask.any(axis=1).all()) or (mask.dtype != np.bool_) or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError('Expected finite flow features with a nonempty prefix mask')
    event_hist = np.asarray(event_hist)
    if event_hist.shape != (n, 128, 640) or not np.isfinite(event_hist).all() or (event_hist < 0).any():
        raise ValueError('Expected finite square-root record histograms of shape (n,128,640)')
    if 'native_mask' in data and np.any(data['native_mask']):
        raise ValueError('Query input cannot include native events')
    data = dict(flow_x=flow, flow_mask=mask, native_x=np.zeros((n, 128, 45), np.float32), native_mask=np.zeros((n, 128), bool))
    indices = np.arange(n)
    refinement = bank['refinement_artifact']
    relation = teacher_model(bank['relation_artifact'], refinement['widths'])
    omitted_relations = {name: [] for name in omit_groups}
    if set(omitted_relations).difference(NAMES):
        raise ValueError('Unknown execution channel')
    members, relations = ([], [])
    for member in bank['members']:
        net, values, ctx, view = member_inputs(member['artifact'], member['context_artifact'], data, indices)
        vectors = member_vectors(net, values, ctx, view, indices, 'flow')
        local = member_tokens(net, ctx, view, indices, 'flow')
        members.append(dict(vectors=vectors, local=local))
        corrected = corrected_view(refinement, view, data, indices, event_hist)
        relations.append(encode_relation(relation, corrected, indices, 'flow'))
        for name in omitted_relations:
            omitted_relations[name].append(encode_relation(relation, zero_relation_group(corrected, name, 'flow'), indices, 'flow'))
    return dict(members=members, relation_views=relations, omitted_relation_views=omitted_relations)

def selected_gallery(bank, selection):
    gallery = bank['gallery_indices']
    if selection is None:
        return (gallery, np.arange(len(gallery)))
    selected = np.asarray(selection)
    if selected.ndim != 1 or selected.dtype.kind not in 'iu' or (not len(selected)) or (len(np.unique(selected)) != len(selected)) or (not np.isin(selected, gallery).all()):
        raise ValueError('Gallery override must contain unique train-role gallery indices')
    selected = np.sort(selected)
    if not np.array_equal(np.unique([bank['rows'][i]['label'] for i in selected]), bank['candidates']):
        raise ValueError('Gallery override must cover every candidate')
    return (selected, np.searchsorted(gallery, selected))

def score_encoded(bank, encoded, *, gallery_indices=None, head_artifact=None, use_flow_support=True, omit_group=None):
    """Compute per-candidate execution components from cached query embeddings."""
    rows, candidates, train = (bank[key] for key in ('rows', 'candidates', 'train_indices'))
    gallery, positions = selected_gallery(bank, gallery_indices)
    head = bank['head_artifact'] if head_artifact is None else head_artifact
    np.testing.assert_array_equal(head['candidates'], candidates)
    if head_artifact is not None or len(gallery) != len(bank['gallery_indices']):
        native_ids = {rows[i]['id'] for i in gallery}
        if set(head.get('enrollment_ids', ())) != native_ids or set(head.get('continued_native_ids', ())) != native_ids:
            raise ValueError('Head override and retrieval must use the same native gallery')
    four, local, relations, head_vectors = ([], [], [], [])
    for member, query in zip(bank['members'], encoded['members'], strict=True):
        support = member['support_indices']
        support_pos = np.searchsorted(train, support)
        components, local_components = ({}, {})
        for name in NAMES:
            q = query['vectors'][name]
            if name == omit_group:
                zero = np.zeros((len(q), len(candidates)), dtype=np.float32)
                for parts in (components, local_components):
                    parts[name] = parts[name + '_seen'] = zero
                continue
            v = member['vectors'][name]
            components[name] = retrieval(q, *gallery_groups(v['native'][positions], rows, gallery))
            q_local, q_mask = query['local'][name]
            saved = member['local'][name]
            similarities = similarity(q_local, q_mask, saved['native'][positions], saved['native_mask'][positions])
            local_components[name] = class_score(similarities, rows, gallery)
            if use_flow_support:
                components[name + '_seen'] = retrieval(q, *gallery_groups(v['flow'][support_pos], rows, support))
                similarities = similarity(q_local, q_mask, saved['flow'], saved['flow_mask'])
                local_components[name + '_seen'] = class_score(similarities, rows, support)
            else:
                components[name + '_seen'] = components[name]
                local_components[name + '_seen'] = local_components[name]
        four.append(combine(components, candidates, member['known'], CHANNEL_WEIGHTS, 1.0, 0.5))
        local.append(combine(local_components, candidates, member['known'], CHANNEL_WEIGHTS, 1.0, 0.5))
        head_vectors.append(np.stack([query['vectors'][n] for n in NAMES], axis=1))
    seen = np.isin(candidates, bank['refinement_artifact']['known'])
    relation_bank, relation_queries = (bank['relation_views'], encoded['relation_views'])
    if omit_group is not None:
        relation_bank = bank['omitted_relation_views'][omit_group]
        relation_queries = encoded['omitted_relation_views'][omit_group]
    for saved, q in zip(relation_bank, relation_queries, strict=True):
        values = retrieval(q, *gallery_groups(saved['native'][positions], rows, gallery))[:, candidates]
        if use_flow_support:
            support_values = retrieval(q, *gallery_groups(saved['flow'], rows, train))[:, candidates]
            values[:, seen] = support_values[:, seen]
        values = Z(values)
        values[:, seen] -= 0.5
        relations.append(values)
    head_vectors = np.stack(head_vectors, axis=1)
    if omit_group is not None:
        head_vectors[:, :, NAMES.index(omit_group)] = 0
    parts = dict(four=np.mean(four, axis=0), local=np.mean(local, axis=0), relation=np.mean(relations, axis=0), head=Z(predict(head, head_vectors)))
    parts['execution'] = sum((weight * parts[name] for name, weight in COEFFICIENTS.items()))
    parts['embedding'] = archived_embedding(head_vectors, relation_queries)
    return parts

def archived_embedding(head_vectors, relation_views):
    n = len(head_vectors)
    core = head_vectors[:, :, :3].reshape(n, -1) / 6.0
    context = head_vectors[:, :, 3].reshape(n, -1) / np.sqrt(12.0)
    relation = np.concatenate(relation_views, axis=1) / np.sqrt(6.0)
    return np.concatenate((core, context, relation), axis=1)
