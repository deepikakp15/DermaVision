-- Repair deployments that still have the original private-photo table schema.
-- This does not modify or delete existing photo rows or Storage objects.

begin;

do $$
begin
    if not exists (
        select 1
        from storage.buckets
        where id = 'dermavision-photos'
    ) then
        raise exception 'The existing dermavision-photos Storage bucket is missing';
    end if;

    if to_regclass('public.dermavision_photos') is null then
        raise exception 'The existing public.dermavision_photos table is missing';
    end if;
end;
$$;

update storage.buckets
set public = false,
    allowed_mime_types = array['image/jpeg', 'image/png', 'image/webp']
where id = 'dermavision-photos';

alter table public.dermavision_photos
    add column if not exists consented_at timestamptz,
    add column if not exists analysis_result jsonb,
    add column if not exists analysis_model_version text,
    add column if not exists analyzed_at timestamptz,
    add column if not exists training_consent_at timestamptz;

alter table public.dermavision_photos
    alter column consented_at drop not null;

do $$
begin
    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.dermavision_photos'::regclass
          and conname = 'dermavision_photos_analysis_object_check'
    ) then
        alter table public.dermavision_photos
            add constraint dermavision_photos_analysis_object_check
            check (
                analysis_result is null
                or jsonb_typeof(analysis_result) = 'object'
            );
    end if;
end;
$$;

create index if not exists dermavision_photos_owner_created_idx
    on public.dermavision_photos (owner_session_hash, created_at desc);

alter table public.dermavision_photos enable row level security;
revoke all on table public.dermavision_photos from public, anon, authenticated;
grant select, insert, update, delete
    on table public.dermavision_photos to service_role;

commit;
