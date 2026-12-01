alter table public.dermavision_photos
    add column if not exists analysis_result jsonb,
    add column if not exists analysis_model_version text,
    add column if not exists analyzed_at timestamptz,
    add column if not exists training_consent_at timestamptz,
    add constraint dermavision_photos_analysis_object_check
        check (analysis_result is null or jsonb_typeof(analysis_result) = 'object');

grant update on table public.dermavision_photos to service_role;

create table if not exists public.dermavision_verified_labels (
    id uuid primary key default gen_random_uuid(),
    photo_id uuid not null references public.dermavision_photos (id) on delete cascade,
    dataset_version text not null check (length(trim(dataset_version)) > 0),
    verified_category_label text not null check (
        verified_category_label in (
            'Redness',
            'dark spots',
            'inflammatory acne',
            'non inflammatory acne black heads',
            'non inflammatory acne white heads',
            'pigmentation',
            'pores',
            'wrinkles'
        )
    ),
    verified_by text not null check (length(trim(verified_by)) > 0),
    verification_reference text not null check (length(trim(verification_reference)) > 0),
    created_at timestamptz not null default now(),
    unique (photo_id, dataset_version)
);

create index if not exists dermavision_verified_labels_dataset_category_idx
    on public.dermavision_verified_labels (dataset_version, verified_category_label);

alter table public.dermavision_verified_labels enable row level security;
revoke all on table public.dermavision_verified_labels from public, anon, authenticated;
grant select, insert, delete on table public.dermavision_verified_labels to service_role;

create or replace function public.require_training_opt_in_for_verified_label()
returns trigger
language plpgsql
as $$
begin
    if not exists (
        select 1
        from public.dermavision_photos
        where id = new.photo_id
          and training_consent_at is not null
    ) then
        raise exception 'Photo has no separate model-development opt-in';
    end if;
    return new;
end;
$$;

drop trigger if exists dermavision_verified_label_requires_opt_in
    on public.dermavision_verified_labels;

create trigger dermavision_verified_label_requires_opt_in
    before insert or update on public.dermavision_verified_labels
    for each row execute function public.require_training_opt_in_for_verified_label();

create table if not exists public.dermavision_training_datasets (
    dataset_version text primary key,
    manifest_sha256 text not null check (manifest_sha256 ~ '^[a-f0-9]{64}$'),
    image_count integer not null check (image_count > 0),
    created_at timestamptz not null default now(),
    revoked_at timestamptz
);

alter table public.dermavision_training_datasets enable row level security;
revoke all on table public.dermavision_training_datasets from public, anon, authenticated;
grant select, insert, update on table public.dermavision_training_datasets to service_role;

create table if not exists public.dermavision_model_releases (
    model_version text primary key,
    dataset_version text not null
        references public.dermavision_training_datasets (dataset_version),
    checkpoint_sha256 text not null check (checkpoint_sha256 ~ '^[a-f0-9]{64}$'),
    evaluation jsonb not null check (jsonb_typeof(evaluation) = 'object'),
    previous_checkpoint_path text not null,
    previous_evaluation_path text,
    previous_training_manifest_path text not null,
    previous_class_mapping_path text not null,
    promoted_at timestamptz not null default now(),
    withdrawn_at timestamptz
);

alter table public.dermavision_model_releases enable row level security;
revoke all on table public.dermavision_model_releases from public, anon, authenticated;
grant select, insert, update on table public.dermavision_model_releases to service_role;
