-- Repair the existing photo table for the backend metadata insert contract.
-- This migration does not rewrite or delete existing photo or analysis data.

begin;

do $$
declare
    schema_mismatches text;
    photo_id_attnum smallint;
begin
    if to_regclass('public.dermavision_photos') is null then
        raise exception 'The existing public.dermavision_photos table is missing';
    end if;

    select string_agg(
        format(
            '%s expected %s, found %s',
            expected.column_name,
            expected.data_type,
            coalesce(actual.data_type, 'missing')
        ),
        '; '
    )
    into schema_mismatches
    from (
        values
            ('id', 'uuid'),
            ('owner_session_hash', 'text'),
            ('storage_path', 'text'),
            ('content_type', 'text'),
            ('byte_size', 'bigint'),
            ('width', 'integer'),
            ('height', 'integer'),
            ('consented_at', 'timestamp with time zone'),
            ('created_at', 'timestamp with time zone')
    ) as expected(column_name, data_type)
    left join information_schema.columns as actual
        on actual.table_schema = 'public'
       and actual.table_name = 'dermavision_photos'
       and actual.column_name = expected.column_name
    where actual.column_name is null
       or actual.data_type <> expected.data_type;

    if schema_mismatches is not null then
        raise exception 'Incompatible dermavision_photos schema: %', schema_mismatches;
    end if;

    if exists (
        select 1
        from information_schema.columns
        where table_schema = 'public'
          and table_name = 'dermavision_photos'
          and column_name in (
              'id',
              'owner_session_hash',
              'storage_path',
              'content_type',
              'byte_size',
              'width',
              'height',
              'created_at'
          )
          and is_nullable = 'YES'
    ) then
        raise exception 'A required dermavision_photos column is unexpectedly nullable';
    end if;

    select attnum
    into photo_id_attnum
    from pg_attribute
    where attrelid = 'public.dermavision_photos'::regclass
      and attname = 'id'
      and not attisdropped;

    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.dermavision_photos'::regclass
          and contype = 'p'
          and conkey = array[photo_id_attnum]::smallint[]
    ) then
        if exists (
            select 1
            from pg_constraint
            where conrelid = 'public.dermavision_photos'::regclass
              and contype = 'p'
        ) then
            raise exception 'dermavision_photos has an unexpected primary key';
        end if;
        alter table public.dermavision_photos
            add constraint dermavision_photos_pkey primary key (id);
    end if;

    if not exists (
        select 1
        from pg_index as index_info
        join pg_attribute as column_info
          on column_info.attrelid = index_info.indrelid
         and column_info.attname = 'storage_path'
         and not column_info.attisdropped
        where index_info.indrelid = 'public.dermavision_photos'::regclass
          and index_info.indisunique
          and index_info.indpred is null
          and index_info.indexprs is null
          and index_info.indnkeyatts = 1
          and index_info.indkey::smallint[] = array[column_info.attnum]::smallint[]
    ) then
        create unique index dermavision_photos_storage_path_uidx
            on public.dermavision_photos (storage_path);
    end if;
end;
$$;

alter table public.dermavision_photos
    add column if not exists analysis_result jsonb,
    add column if not exists analysis_model_version text,
    add column if not exists analyzed_at timestamptz,
    add column if not exists training_consent_at timestamptz;

alter table public.dermavision_photos
    alter column consented_at drop not null,
    alter column analysis_result drop not null,
    alter column analysis_model_version drop not null,
    alter column analyzed_at drop not null,
    alter column training_consent_at drop not null;

alter table public.dermavision_photos
    alter column created_at set default now();

do $$
declare
    schema_mismatches text;
begin
    select string_agg(
        format(
            '%s expected %s, found %s',
            expected.column_name,
            expected.data_type,
            coalesce(actual.data_type, 'missing')
        ),
        '; '
    )
    into schema_mismatches
    from (
        values
            ('analysis_result', 'jsonb'),
            ('analysis_model_version', 'text'),
            ('analyzed_at', 'timestamp with time zone'),
            ('training_consent_at', 'timestamp with time zone')
    ) as expected(column_name, data_type)
    left join information_schema.columns as actual
        on actual.table_schema = 'public'
       and actual.table_name = 'dermavision_photos'
       and actual.column_name = expected.column_name
    where actual.column_name is null
       or actual.data_type <> expected.data_type;

    if schema_mismatches is not null then
        raise exception 'Incompatible optional dermavision_photos schema: %', schema_mismatches;
    end if;

    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.dermavision_photos'::regclass
          and conname = 'dermavision_photos_owner_session_hash_shape_check'
    ) then
        alter table public.dermavision_photos
            add constraint dermavision_photos_owner_session_hash_shape_check
            check (length(owner_session_hash) = 64) not valid;
    end if;

    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.dermavision_photos'::regclass
          and conname = 'dermavision_photos_content_type_supported_check'
    ) then
        alter table public.dermavision_photos
            add constraint dermavision_photos_content_type_supported_check
            check (content_type in ('image/jpeg', 'image/png', 'image/webp')) not valid;
    end if;

    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.dermavision_photos'::regclass
          and conname = 'dermavision_photos_byte_size_supported_check'
    ) then
        alter table public.dermavision_photos
            add constraint dermavision_photos_byte_size_supported_check
            check (byte_size > 0 and byte_size <= 20971520) not valid;
    end if;

    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.dermavision_photos'::regclass
          and conname = 'dermavision_photos_width_minimum_check'
    ) then
        alter table public.dermavision_photos
            add constraint dermavision_photos_width_minimum_check
            check (width >= 160) not valid;
    end if;

    if not exists (
        select 1
        from pg_constraint
        where conrelid = 'public.dermavision_photos'::regclass
          and conname = 'dermavision_photos_height_minimum_check'
    ) then
        alter table public.dermavision_photos
            add constraint dermavision_photos_height_minimum_check
            check (height >= 160) not valid;
    end if;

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
            ) not valid;
    end if;
end;
$$;

create index if not exists dermavision_photos_owner_created_idx
    on public.dermavision_photos (owner_session_hash, created_at desc);

alter table public.dermavision_photos enable row level security;
revoke all on table public.dermavision_photos from public, anon, authenticated;
grant select, insert, update, delete
    on table public.dermavision_photos to service_role;

notify pgrst, 'reload schema';

commit;
