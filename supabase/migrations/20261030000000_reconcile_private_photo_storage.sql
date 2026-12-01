-- Reconcile photo storage against the current FastAPI upload contract.
-- Safe to run after either the original migration alone or all photo migrations.

insert into storage.buckets (
    id,
    name,
    public,
    file_size_limit,
    allowed_mime_types
)
values (
    'dermavision-photos',
    'dermavision-photos',
    false,
    15728640,
    array['image/jpeg', 'image/png', 'image/webp']
)
on conflict (id) do update set
    name = excluded.name,
    public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

create table if not exists public.dermavision_photos (
    id uuid primary key,
    owner_session_hash text not null check (length(owner_session_hash) = 64),
    storage_path text not null unique,
    content_type text not null check (content_type in ('image/jpeg', 'image/png', 'image/webp')),
    byte_size bigint not null check (byte_size > 0 and byte_size <= 15728640),
    width integer not null check (width >= 160),
    height integer not null check (height >= 160),
    consented_at timestamptz,
    created_at timestamptz not null default now()
);

alter table public.dermavision_photos
    add column if not exists analysis_result jsonb,
    add column if not exists analysis_model_version text,
    add column if not exists analyzed_at timestamptz,
    add column if not exists training_consent_at timestamptz;

alter table public.dermavision_photos
    alter column consented_at drop not null;

alter table public.dermavision_photos
    drop constraint if exists dermavision_photos_analysis_object_check;

alter table public.dermavision_photos
    add constraint dermavision_photos_analysis_object_check
    check (analysis_result is null or jsonb_typeof(analysis_result) = 'object');

alter table public.dermavision_photos enable row level security;
revoke all on table public.dermavision_photos from public, anon, authenticated;
grant select, insert, update, delete on table public.dermavision_photos to service_role;
