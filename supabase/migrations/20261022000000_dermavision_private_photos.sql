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
    20971520,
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
    byte_size bigint not null check (byte_size > 0 and byte_size <= 20971520),
    width integer not null check (width >= 160),
    height integer not null check (height >= 160),
    consented_at timestamptz not null,
    created_at timestamptz not null default now()
);

create index if not exists dermavision_photos_owner_created_idx
    on public.dermavision_photos (owner_session_hash, created_at desc);

alter table public.dermavision_photos enable row level security;
revoke all on table public.dermavision_photos from public, anon, authenticated;
grant select, insert, delete on table public.dermavision_photos to service_role;